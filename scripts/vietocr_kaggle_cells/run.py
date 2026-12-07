LAST = OUTPUT / "last.pt"
BEST = OUTPUT / "best_macro_cer.pt"
EVAL_SETUP = dict(experiment=EXPERIMENT, model=MODEL_ARGS, image_height=IMAGE_HEIGHT, image_mode="L",
                  resize="bilinear", white_pad_stride=IMAGE_STRIDE, mean=IMAGE_MEAN, std=IMAGE_STD,
                  max_width=EVAL_MAX_WIDTH, max_decode_steps=MAX_DECODE_STEPS)


def check_data():
    domains = {domain: [row for row in VAL_ROWS if row[2] == domain] for domain in DOMAINS}
    rows = [row for group in domains.values() for row in group[:3]]
    dataset = LineDataset(rows, EVAL_MAX_WIDTH)
    try:
        pixels, widths, _, _, _ = collate_lines([dataset[index] for index in range(len(dataset))])
    finally:
        if dataset.reader is not None:
            dataset.reader.close()
    images, _ = to_gpu(pixels, widths)
    assert images.shape[:3] == (len(rows), 1, IMAGE_HEIGHT)
    assert images.shape[-1] % IMAGE_STRIDE == 0 and images.shape[-1] <= EVAL_MAX_WIDTH
    assert images.amin() >= -1 and images.amax() <= 1
    print(f"Kiểm tra OK: {len(domains)} miền, đọc được {len(rows)} ảnh mẫu, shape {tuple(images.shape)}.")


def run_training():
    train, sampler = make_loader(LineDataset(TRAIN_ROWS, TRAIN_MAX_WIDTH), TRAIN_BATCH, True, WORKERS)
    val, _ = make_loader(LineDataset(VAL_ROWS, EVAL_MAX_WIDTH), EVAL_BATCH, False, min(2, WORKERS))
    updates = len(sampler)
    warmup = min(WARMUP_UPDATES, updates)
    config = dict(eval=EVAL_SETUP, split_sha256=SPLIT_HASHES, seed=SEED, batch=TRAIN_BATCH,
                  eval_batch=EVAL_BATCH, train_width=TRAIN_MAX_WIDTH, val_per_domain=VAL_PER_DOMAIN,
                  lr=MAX_LR, min_lr=MIN_LR, warmup=warmup, weight_decay=WEIGHT_DECAY,
                  label_smoothing=LABEL_SMOOTHING, prefix_mask=PREFIX_MASK, grad_clip=GRAD_CLIP,
                  moe_aux_weight=MOE_AUX_WEIGHT, router_z_weight=ROUTER_Z_WEIGHT, ctc_weight=CTC_WEIGHT,
                  ema_decay=EMA_DECAY, ema_interval=EMA_INTERVAL,
                  min_delta=MIN_DELTA, early_patience=EARLY_PATIENCE, lr_patience=LR_PATIENCE,
                  code_sha256=CODE_SHA256)
    model = make_model()
    ema = ModelEMA(model)
    optimizer = new_optimizer(model)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=LR_PATIENCE,
        threshold=MIN_DELTA, threshold_mode="abs", min_lr=MIN_LR)
    manifest = dict(architecture="VGG19-BN + Transformer with Top-1 MoE", experiment=EXPERIMENT, training=config,
                    parameters=sum(p.numel() for p in model.parameters()),
                    device=torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else str(DEVICE),
                    torch=str(torch.__version__), cuda=torch.version.cuda)
    history, progress = [], new_progress()
    epoch, step, best_epoch, best_step, stale = 1, 0, 0, 0, 0
    best_epoch_fraction = 0.0
    best_cer = anchor = math.inf
    source = OUTPUT if LAST.is_file() else RESUME_DIR

    def save_best():
        atomic_save(dict(epoch=best_epoch, step=best_step, epoch_fraction=best_epoch_fraction,
                         selection_cer=best_cer, model_state_dict=ema.model.state_dict(), weight_kind="ema",
                         eval_setup=EVAL_SETUP, split_sha256=SPLIT_HASHES, vocab=VOCAB,
                         architecture=manifest["architecture"]), BEST)

    if source is not None:
        ckpt = torch.load(source / "last.pt", map_location="cpu", weights_only=True)
        saved_config = dict(ckpt["config"])
        if saved_config["code_sha256"] == LEGACY_CODE_SHA256:
            saved_config["code_sha256"] = CODE_SHA256
        if saved_config != config:
            raise ValueError("State resume dùng cấu hình hoặc split khác. Kiểm tra README.")
        model.load_state_dict(ckpt["model"], strict=True)
        ema.model.load_state_dict(ckpt["ema"], strict=True)
        ema.step = ckpt["ema_step"]
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        torch.set_rng_state(ckpt["cpu_rng"])
        if DEVICE.type == "cuda":
            torch.cuda.set_rng_state(ckpt["cuda_rng"], DEVICE)
        epoch, step, progress, history = (ckpt[key] for key in ("epoch", "step", "progress", "history"))
        for record in (progress, *history):
            record.setdefault("skipped_batches", 0)
            record.setdefault("skipped_rows", 0)
        best_epoch, best_cer, stale, anchor = (ckpt[key] for key in ("best_epoch", "best_cer", "stale", "anchor"))
        best_step, best_epoch_fraction = ckpt["best_step"], ckpt["best_epoch_fraction"]
        del ckpt
        if best_epoch:
            old_best = source / "best_macro_cer.pt"
            payload = torch.load(old_best, map_location="cpu", weights_only=True) if old_best.is_file() else None
            same_best = (payload is not None and payload.get("step") == best_step
                         and payload.get("selection_cer") == best_cer
                         and payload.get("eval_setup") == EVAL_SETUP
                         and payload.get("split_sha256") == SPLIT_HASHES
                         and payload.get("vocab") == VOCAB)
            if not same_best:
                if best_step != step:
                    raise FileNotFoundError("Cần best_macro_cer.pt từ cùng lượt train đã lưu last.pt.")
                save_best()
            elif source != OUTPUT:
                atomic_save(payload, BEST)
            del payload
        print(f"Tiếp tục epoch {epoch}, batch đã hoàn tất {progress['next_batch']:,}/{updates:,}")
    else:
        if BEST.exists():
            raise FileExistsError("Thư mục có best nhưng thiếu last.pt. Hãy chọn OUTPUT mới để train.")
        print("Khởi tạo toàn bộ VGG, Transformer và các expert từ đầu.")

    last_written = None

    def save_state():
        nonlocal last_written
        atomic_save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         ema=ema.model.state_dict(), ema_step=ema.step,
                         scheduler=scheduler.state_dict(), cpu_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(DEVICE) if DEVICE.type == "cuda" else None,
                         epoch=epoch, step=step, progress=progress, history=history, best_epoch=best_epoch,
                         best_step=best_step, best_epoch_fraction=best_epoch_fraction,
                         best_cer=best_cer, stale=stale, anchor=anchor), LAST)
        last_written = epoch, progress["next_batch"], step, len(history)

    atomic_json(manifest, OUTPUT / "run_manifest.json")
    save_run_history(history)
    print(f"{manifest['parameters']:,} tham số | {updates:,} batch/epoch | {warmup:,} bước warmup")
    if EXPERIMENT == "position_attention":
        print("Position Attention | BF16 với tích lũy GEMM FP32 | thử lại FP32 khi gradient lỗi | "
              f"lưu mỗi {PERIODIC_SAVE_MINUTES} phút", flush=True)
    next_save = monotonic() + PERIODIC_SAVE_MINUTES * 60
    reason = "max_epochs"
    while MAX_EPOCHS is None or epoch <= MAX_EPOCHS:
        if stale >= EARLY_PATIENCE:
            reason = "early_stopping"
            break
        if monotonic() >= DEADLINE:
            reason = "time_limit"
            break
        recent = history[-2:]
        reserve = (max(row["validation_seconds"] for row in recent) * 1.35 + 60
                   if recent else FIRST_VALIDATION_RESERVE_MINUTES * 60)
        train_deadline = DEADLINE - reserve

        sampler.epoch = epoch
        sampler.start = progress["next_batch"]
        model.train()
        started = monotonic()
        try:
            if started < train_deadline and sampler.start < updates:
                for batch in tqdm(train, desc=f"Epoch {epoch}", initial=sampler.start, total=updates):
                    check_budget()
                    if monotonic() >= train_deadline:
                        break
                    result = train_batch(model, optimizer, batch, step, warmup)
                    if result is None:
                        if progress["skipped_batches"] >= 3:
                            reason = "nonfinite_batch_limit"
                            print(f"Dừng an toàn ở epoch {epoch}, batch {progress['next_batch'] + 1:,}/{updates:,} "
                                  "sau 3 batch đã bỏ trong epoch này. Đang lưu last.pt.", flush=True)
                            break
                        progress["skipped_batches"] += 1
                        progress["skipped_rows"] += len(batch[0])
                        print(f"Bỏ batch {progress['next_batch'] + 1:,}/{updates:,} của epoch {epoch} "
                              f"({progress['skipped_batches']}/3).", flush=True)
                    else:
                        loss_stats, count, ctc_items = result
                        step += 1
                        ema.update(step)
                        progress["seen"] += count
                        progress["ctc_items"] += ctc_items
                        for index, value in enumerate(loss_stats[:4]):
                            progress["loss_sums"][index] += value * count
                        progress["loss_sums"][4] += loss_stats[4] * ctc_items
                    progress["next_batch"] += 1
                    if EXPERIMENT == "position_attention" and (progress["next_batch"] % 250 == 0 or
                                                                 progress["next_batch"] == 1):
                        print(f"Epoch {epoch} | batch {progress['next_batch']:,}/{updates:,} | "
                              f"{step:,} cập nhật | bỏ {progress['skipped_batches']} batch", flush=True)
                    if monotonic() >= next_save:
                        progress["train_seconds"] += monotonic() - started
                        save_state()
                        started = monotonic()
                        next_save = started + PERIODIC_SAVE_MINUTES * 60
        except BudgetReached:
            reason = "time_limit_during_training"
            break
        finally:
            progress["train_seconds"] += monotonic() - started

        if reason == "nonfinite_batch_limit":
            break

        complete = progress["next_batch"] == updates
        consumed_rows = progress["seen"] + progress["skipped_rows"]
        if complete:
            assert consumed_rows == len(train.dataset)
        if not progress["seen"] or (not complete and history and step == history[-1]["step"]):
            reason = "time_reserved_for_validation"
            break
        fraction = consumed_rows / len(train.dataset)
        if not complete:
            print(f"Chừa {duration_label(DEADLINE - monotonic())} để chấm checkpoint sau {fraction:.1%} epoch {epoch}.")

        optimizer.zero_grad(set_to_none=True)
        ema.prepare_validation(step)
        started = monotonic()
        try:
            check_budget()
            report = score(ema.model, val)
        except BudgetReached:
            reason = "time_limit_during_validation"
            break
        current = report["macro"]["cer"]
        improved = current < best_cer
        if improved:
            best_cer, best_epoch, best_step, best_epoch_fraction = current, epoch, step, fraction
        if complete:
            scheduler.step(current)
            if current < anchor - MIN_DELTA:
                anchor, stale = current, 0
            else:
                stale += 1
        train_loss, ocr_loss, router_balance, router_z = (value / progress["seen"] for value in progress["loss_sums"][:4])
        ctc_stats = {}
        if CTC_WEIGHT:
            items = progress["ctc_items"]
            ctc_stats = dict(ctc_loss=progress["loss_sums"][4] / items if items else None,
                             ctc_eligible=items, ctc_skipped=progress["seen"] - items)
        history.append(dict(epoch=epoch, step=step, epoch_fraction=fraction, complete_epoch=complete,
                            train_loss=train_loss, ocr_loss=ocr_loss, router_aux_loss=router_balance,
                            router_z_loss=router_z,
                            train_seconds=progress["train_seconds"], validation_seconds=monotonic() - started,
                            macro_cer=current, macro_wer=report["macro"]["wer"],
                            macro_exact_match=report["macro"]["exact_match"],
                            next_lr=optimizer.param_groups[0]["lr"], stale_epochs=stale,
                            validation=report, routing=model.take_router_counts(reset=complete), **ctc_stats,
                            skipped_batches=progress["skipped_batches"], skipped_rows=progress["skipped_rows"]))
        print(f"Epoch {epoch} ({fraction:.1%}) | Macro-CER EMA {current:.3f}% | "
              f"best {best_cer:.3f}% @ bước {best_step:,} | "
              f"chững {stale}/{EARLY_PATIENCE} | LR tiếp theo {optimizer.param_groups[0]['lr']:.2g} | "
              f"train {duration_label(progress['train_seconds'])} | "
              f"validation {duration_label(history[-1]['validation_seconds'])}")
        if complete:
            epoch += 1
            progress = new_progress()
        save_state()
        if improved:
            save_best()
        save_run_history(history)
        if not complete:
            reason = "time_limit_after_partial_validation"
            break
        next_save = monotonic() + PERIODIC_SAVE_MINUTES * 60

    # Also saves state when the clock expires in the middle of an epoch or its validation.
    if last_written != (epoch, progress["next_batch"], step, len(history)):
        save_state()
    summary = dict(reason=reason, epochs_completed=sum(row["complete_epoch"] for row in history), next_epoch=epoch,
                   next_batch=progress["next_batch"], skipped_batches_in_epoch=progress["skipped_batches"],
                   best_epoch=best_epoch or None,
                   best_step=best_step or None, best_epoch_fraction=best_epoch_fraction if best_epoch else None,
                   best_macro_cer=best_cer if best_epoch else None, elapsed_minutes=(monotonic() - SESSION_START) / 60)
    atomic_json(summary, OUTPUT / "run_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Output:", OUTPUT)


def run_smoke():
    model = make_model()
    ema = ModelEMA(model)
    # Include wide lines for the GPU check, then exercise greedy on one small batch.
    long_rows = sorted(TRAIN_ROWS, key=lambda row: len(row[1]), reverse=True)[:TRAIN_BATCH * 3]
    train, _ = make_loader(LineDataset(long_rows, TRAIN_MAX_WIDTH), TRAIN_BATCH, False, 0)
    optimizer = new_optimizer(model)
    started = monotonic()
    for step, batch in enumerate(train):
        check_budget()
        result = train_batch(model, optimizer, batch, step, WARMUP_UPDATES)
        if result is None:
            raise RuntimeError(f"Smoke không cập nhật được batch {step + 1} sau khi thử lại.")
        (loss, _, router_loss, router_z, ctc_loss), count, ctc_items = result
        ema.update(step + 1, force=True)
        details = f" | CTC {ctc_loss:.4f} ({ctc_items}/{count} dòng)" if CTC_WEIGHT else ""
        print(f"Train batch {step + 1} | {count} dòng | width {batch[0].shape[-1]} | "
              f"loss {loss:.4f} | router aux {router_loss:.4f} | router z {router_z:.4f}{details}")
    print(f"Train smoke {monotonic() - started:.1f}s")
    optimizer.zero_grad(set_to_none=True)
    val_rows = sorted(VAL_ROWS, key=lambda row: len(row[1]), reverse=True)[:EVAL_BATCH]
    val, _ = make_loader(LineDataset(val_rows, EVAL_MAX_WIDTH), EVAL_BATCH, False, 0)
    pixels, widths, _, _, _ = next(iter(val))
    ema.prepare_validation(step + 1)
    with amp():
        output, _ = ema.model.generate(*to_gpu(pixels, widths), MAX_DECODE_STEPS, stop_after=16)
    print(f"Greedy OK trên {len(output)} ảnh | width {pixels.shape[-1]} | cache {MAX_DECODE_STEPS} bước.")
    if DEVICE.type == "cuda":
        print(f"GPU peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def run_test():
    source = TEST_CHECKPOINT or ((RESUME_DIR / BEST.name) if RESUME_DIR else BEST)
    weights = torch.load(source, map_location="cpu", weights_only=True)
    if (weights["split_sha256"] != SPLIT_HASHES or weights["vocab"] != VOCAB
            or weights["eval_setup"] != EVAL_SETUP):
        raise ValueError("Cấu hình giải mã, vocab hoặc split test khác checkpoint.")
    model = make_model()
    model.load_state_dict(weights["model_state_dict"], strict=True)
    print(f"Test checkpoint epoch {weights['epoch']} ({weights.get('epoch_fraction', 1.0):.1%}) | "
          f"val Macro-CER {weights['selection_cer']:.3f}%")
    del weights
    loader, _ = make_loader(LineDataset(TEST_ROWS, EVAL_MAX_WIDTH), EVAL_BATCH, False, WORKERS)
    try:
        report = score(model, loader, unseen=UNSEEN, predictions_path=OUTPUT / "test_predictions.csv")
    except BudgetReached:
        print("Hết thời gian dành cho test trước khi chấm đủ split.")
        return
    atomic_json(report, OUTPUT / "test_metrics.json")
    path = OUTPUT / "test_metrics.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("split", "n", "cer", "wer", "exact_match", "no_eos"))
        writer.writeheader()
        writer.writerows(dict(split=split, **record) for split, record in report.items())
    print(json.dumps(report, ensure_ascii=False, indent=2))


{"check": check_data, "smoke": run_smoke, "train": run_training, "test": run_test}[MODE]()
