from torch.torch_version import TorchVersion


def verify_available_hashes(variant, recorded):
    matched = sorted(SPLIT_HASHES.keys() & recorded.keys())
    for filename in matched:
        if SPLIT_HASHES[filename] != recorded[filename]:
            raise ValueError(f"SHA-256 Stage 1 không khớp checkpoint {variant} ở {filename}.")
    return matched


def load_crnn_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    ctc = vocab_data["ctc"]
    expected = dict(input_height=IMAGE_HEIGHT, stride=IMAGE_STRIDE, static_mean=IMAGE_MEAN, static_std=IMAGE_STD)
    config = payload["config"]
    if payload["vocab"] != ctc["vocab"] or any(config[key] != value for key, value in expected.items()):
        raise ValueError(f"Vocab CTC hoặc tiền xử lý khác checkpoint CRNN: {path}")
    verified = verify_available_hashes("CRNN", payload.get("split_sha256", {}))
    model = CRNN(len(ctc["vocab"]))
    model.load_state_dict(payload["model_state_dict"], strict=True)
    info = dict(path=str(path), epoch=payload["epoch"], weight_kind="raw", decoding="ctc_greedy",
                val_macro_cer=payload.get("macro_cer", payload.get("val_cer")), verified_split_hashes=verified)
    return model, info


def load_hoang_checkpoint(path):
    # The Drive checkpoint's environment metadata stores torch.__version__ as a TorchVersion.
    with torch.serialization.safe_globals([TorchVersion]):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload["config"]
    expected = dict(height=IMAGE_HEIGHT, stride=IMAGE_STRIDE, mean=IMAGE_MEAN, std=IMAGE_STD,
                    eval_max_width=EVAL_MAX_WIDTH)
    if (payload["vocab"] != VOCAB or (PAD, BOS, EOS) != (0, 1, 2)
            or any(config["data"][key] != value for key, value in expected.items())
            or config["decoding"]["method"] != "greedy"):
        raise ValueError(f"Vocab, tiền xử lý hoặc giải mã khác checkpoint Model 2 của Hoàng: {path}")
    verified = verify_available_hashes("Model 2 của Hoàng", payload.get("data_hashes", {}))
    model = HoangCNNTransformer(len(VOCAB), config["model"])
    model.load_state_dict(payload["model"], strict=True)
    info = dict(path=str(path), epoch=payload["epoch"], weight_kind=payload["weights"], decoding="greedy",
                val_macro_cer=payload["macro_cer"], verified_split_hashes=verified,
                checkpoint_decode_limit=config["decoding"]["max_new_tokens"], test_decode_limit=MAX_DECODE_STEPS)
    return model, info


def load_reference_or_vietocr(variant, path):
    if variant == "crnn":
        return load_crnn_checkpoint(path)
    if variant == "hoang_transformer":
        return load_hoang_checkpoint(path)
    return load_vietocr_checkpoint(variant, path)


def predict_reference_or_vietocr(variant, model, images, widths):
    if variant != "crnn":
        return predict_autoregressive(variant, model, images, widths)
    logits = model(images)
    token_rows = logits.argmax(dim=-1).transpose(0, 1).tolist()
    lengths = (widths // IMAGE_STRIDE).clamp(min=1, max=logits.size(0)).tolist()
    ctc = vocab_data["ctc"]
    blank = ctc["blank_idx"]
    vocab = ctc["vocab"]
    predictions = []
    for tokens, length in zip(token_rows, lengths, strict=True):
        previous = blank
        chars = []
        for token in tokens[:length]:
            if token != blank and token != previous:
                chars.append(vocab[token])
            previous = token
        predictions.append("".join(chars))
    return predictions, [None] * len(predictions)
