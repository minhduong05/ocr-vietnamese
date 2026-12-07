try:
    from rapidfuzz.distance.Levenshtein import distance as edit_distance
except ImportError:
    def edit_distance(hypothesis, reference):
        # Bit-parallel Levenshtein distance for characters or whitespace-delimited words.
        if not reference:
            return len(hypothesis)
        match = {}
        for index, item in enumerate(reference):
            match[item] = match.get(item, 0) | (1 << index)
        positive, negative = ~0, 0
        score, high = len(reference), 1 << (len(reference) - 1)
        for item in hypothesis:
            equal = match.get(item, 0)
            vertical = equal | negative
            horizontal = (((equal & positive) + positive) ^ positive) | equal
            pos_delta = negative | ~(horizontal | positive)
            neg_delta = positive & horizontal
            score += bool(pos_delta & high) - bool(neg_delta & high)
            pos_delta = (pos_delta << 1) | 1
            neg_delta <<= 1
            positive = neg_delta | ~(vertical | pos_delta)
            negative = pos_delta & vertical
        return score


class Counts:
    def __init__(self):
        self.n = self.chars = self.words = self.char_errors = self.word_errors = 0
        self.exact = self.no_eos = 0

    def add(self, reference, prediction, no_eos):
        ref_words = reference.split()
        self.n += 1
        self.chars += len(reference)
        self.words += max(1, len(ref_words))
        self.char_errors += edit_distance(prediction, reference)
        self.word_errors += edit_distance(prediction.split(), ref_words)
        self.exact += reference == prediction
        self.no_eos += no_eos

    def report(self):
        return dict(n=self.n, cer=100 * self.char_errors / self.chars,
                    wer=100 * self.word_errors / self.words, exact_match=100 * self.exact / self.n,
                    no_eos=self.no_eos)


class BudgetReached(Exception):
    pass


def check_budget():
    if monotonic() >= DEADLINE:
        raise BudgetReached


def to_gpu(pixels, widths):
    pixels = pixels.to(DEVICE, dtype=torch.float32, non_blocking=True)
    pixels = pixels.div_(255.0).sub_(IMAGE_MEAN).div_(IMAGE_STD)
    return pixels, widths.to(DEVICE, non_blocking=True)


def make_model():
    model = VietOCRTransformer(len(VOCAB), PAD, BOS, EOS, **MODEL_ARGS).to(DEVICE)
    model.backbone.to(memory_format=torch.channels_last)
    return model


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16) if DEVICE.type == "cuda" else nullcontext()


def greedy_text(ids):
    text = []
    for token in ids:
        if token == EOS:
            break
        if token not in (PAD, BOS):
            text.append(VOCAB[token])
    return "".join(text)


@torch.inference_mode()
def score(model, loader, *, unseen=None, predictions_path=None):
    model.eval()
    counts = {domain: Counts() for domain in (*DOMAINS, "all")}
    if unseen is not None:
        counts["unseen"] = Counts()
    partial = predictions_path.with_suffix(".part") if predictions_path else None
    context = partial.open("w", encoding="utf-8", newline="") if partial else nullcontext()
    try:
        with context as stream:
            writer = csv.writer(stream) if stream is not None else None
            if writer:
                writer.writerow(("path", "domain", "reference", "prediction", "no_eos"))
            for pixels, widths, _, _, refs in tqdm(loader, desc="Greedy eval", leave=False):
                check_budget()
                with amp():
                    output, no_eos = model.generate(*to_gpu(pixels, widths), MAX_DECODE_STEPS)
                for (path, ref, domain), ids, missed in zip(refs, output, no_eos, strict=True):
                    pred = greedy_text(ids)
                    counts[domain].add(ref, pred, missed)
                    counts["all"].add(ref, pred, missed)
                    if unseen is not None and path in unseen:
                        counts["unseen"].add(ref, pred, missed)
                    if writer:
                        writer.writerow((path, domain, ref, pred, int(missed)))
        assert counts["all"].n == len(loader.dataset)
        if partial:
            partial.replace(predictions_path)
    except Exception:
        if partial:
            partial.unlink(missing_ok=True)
        raise
    report = {key: value.report() for key, value in counts.items()}
    report["macro"] = {key: sum(report[domain][key] for domain in DOMAINS) / len(DOMAINS)
                       for key in ("cer", "wer", "exact_match")}
    return report


def new_optimizer(model):
    groups = [
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": WEIGHT_DECAY},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=MAX_LR,
                             betas=(0.9, 0.98), eps=1e-9, fused=DEVICE.type == "cuda")


class ModelEMA:
    def __init__(self, model):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.step = 0
        self.weights = list(self.model.parameters())
        self.online_weights = [parameter.detach() for parameter in model.parameters()]
        buffers = dict(model.named_buffers())
        self.buffer_pairs = [(value, buffers[name]) for name, value in self.model.named_buffers()
                             if not name.endswith("expert_tokens")]

    @torch.no_grad()
    def update(self, step, *, force=False):
        delta = step - self.step
        if delta <= 0 or (delta < EMA_INTERVAL and not force):
            return
        decay = min(EMA_DECAY, (step + 1) / (step + 10)) ** delta
        torch._foreach_lerp_(self.weights, self.online_weights, 1 - decay)
        self.step = step

    @torch.no_grad()
    def prepare_validation(self, step):
        self.update(step, force=True)
        for averaged, current in self.buffer_pairs:
            averaged.copy_(current)


def auxiliary_ctc_loss(frame_logits, widths, padded_targets):
    # Stage 1 labels end with EOS; CTC consumes just real characters.
    is_char = padded_targets.ne(PAD) & padded_targets.ne(EOS)
    repeats = (padded_targets[:, 1:] == padded_targets[:, :-1]) & is_char[:, 1:]
    target_lengths = is_char.sum(dim=1)
    input_lengths = widths // IMAGE_STRIDE
    eligible = (target_lengths > 0) & (input_lengths >= target_lengths + repeats.sum(dim=1))
    rows = eligible.nonzero(as_tuple=True)[0]
    if not rows.numel():
        return frame_logits.new_zeros((), dtype=torch.float32), 0
    targets = SEQ_TO_CTC[padded_targets.index_select(0, rows)]
    log_probs = frame_logits.index_select(0, rows.to(frame_logits.device)).float().log_softmax(-1)
    loss = F.ctc_loss(
        log_probs.transpose(0, 1).contiguous(), targets.to(frame_logits.device),
        input_lengths.index_select(0, rows), target_lengths.index_select(0, rows),
        blank=CTC_BLANK, reduction="mean", zero_infinity=False,
    )
    return loss, rows.numel()


def backward_batch(model, batch, *, use_bf16):
    pixels, cpu_widths, ids, cpu_targets, _ = batch
    images, widths = to_gpu(pixels, cpu_widths)
    ids, target = (tensor.to(DEVICE, non_blocking=True) for tensor in (ids, cpu_targets))
    if PREFIX_MASK:
        eligible = ids.ne(PAD) & ids.ne(BOS) & ids.ne(EOS)
        selected = torch.rand(ids.shape, device=DEVICE) < PREFIX_MASK
        ids = ids.masked_fill(eligible & selected, -1)
    with amp() if use_bf16 else nullcontext():
        output = model(images, widths, ids, return_router_stats=True, return_ctc=bool(CTC_WEIGHT))
        logits, router = output[:2]
        ocr_loss = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(),
                                   ignore_index=PAD, label_smoothing=LABEL_SMOOTHING)
        router_balance, router_z = router.unbind()
        loss = ocr_loss + MOE_AUX_WEIGHT * router_balance + ROUTER_Z_WEIGHT * router_z
    ctc_items = 0
    ctc_loss = loss.new_zeros(())
    if CTC_WEIGHT:
        ctc_loss, ctc_items = auxiliary_ctc_loss(output[2], cpu_widths, cpu_targets)
        loss = loss + CTC_WEIGHT * ctc_loss
    loss.backward()
    stats = torch.stack((loss.detach(), ocr_loss.detach(), router_balance.detach(),
                         router_z.detach(), ctc_loss.detach()))
    return stats, len(images), ctc_items


def position_training_step(model, optimizer, batch, step):
    # Forward updates these buffers even if the optimizer step is rejected.
    mutable_suffixes = ("running_mean", "running_var", "num_batches_tracked", "expert_tokens")
    buffers = [value for name, value in model.named_buffers() if name.endswith(mutable_suffixes)]
    originals = [value.clone() for value in buffers]
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(DEVICE) if DEVICE.type == "cuda" else None

    def restore():
        optimizer.zero_grad(set_to_none=True)
        for value, original in zip(buffers, originals):
            value.copy_(original)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, DEVICE)

    def attempt(*, use_bf16):
        stats, count, ctc_items = backward_batch(model, batch, use_bf16=use_bf16)
        parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
        norm = nn.utils.get_total_norm([parameter.grad for parameter in parameters])
        *losses, norm_value = torch.cat((stats, norm.reshape(1))).tolist()
        if math.isfinite(norm_value) and all(map(math.isfinite, losses)):
            nn.utils.clip_grads_with_norm_(parameters, GRAD_CLIP, norm)
            return losses, count, ctc_items
        dtype = "BF16" if use_bf16 else "FP32"
        print(f"Batch lỗi số học ở bước cập nhật {step + 1:,} | {dtype} | "
              f"width {batch[0].shape[-1]} | {batch[2].shape[1]} token | "
              f"loss {losses[0]:.6g} | grad norm {norm_value:.6g}", flush=True)
        return None

    result = attempt(use_bf16=True)
    if result is not None:
        return result

    restore()
    matmul_precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        result = attempt(use_bf16=False)
    except torch.cuda.OutOfMemoryError:
        print("GPU hết bộ nhớ khi thử lại batch bằng FP32.", flush=True)
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
    if result is not None:
        print(f"Thử lại FP32 thành công ở bước {step + 1:,}.", flush=True)
    else:
        restore()
    return result


def train_batch(model, optimizer, batch, step, warmup_steps):
    previous_lrs = [group["lr"] for group in optimizer.param_groups]
    if step < warmup_steps:
        factor = 0.1 + 0.9 * (step + 1) / warmup_steps
        for group in optimizer.param_groups:
            group["lr"] = MAX_LR * factor
    optimizer.zero_grad(set_to_none=True)
    if EXPERIMENT == "position_attention":
        result = position_training_step(model, optimizer, batch, step)
        if result is None:
            for group, previous_lr in zip(optimizer.param_groups, previous_lrs):
                group["lr"] = previous_lr
        else:
            optimizer.step()
        return result

    stats, count, ctc_items = backward_batch(model, batch, use_bf16=True)
    nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
    optimizer.step()
    return stats.tolist(), count, ctc_items


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def atomic_json(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_run_history(history):
    atomic_json(history, OUTPUT / "history.json")
    if history:
        path = OUTPUT / "history.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            scalar_rows = [{key: value for key, value in row.items() if key not in ("validation", "routing")}
                           for row in history]
            writer = csv.DictWriter(stream, fieldnames=list(scalar_rows[0]))
            writer.writeheader()
            writer.writerows(scalar_rows)
        temporary.replace(path)


def new_progress():
    return dict(next_batch=0, seen=0, loss_sums=[0.0] * 5, ctc_items=0, train_seconds=0.0,
                skipped_batches=0, skipped_rows=0)


def duration_label(seconds):
    return f"{max(0, seconds) / 60:.1f} phút"
