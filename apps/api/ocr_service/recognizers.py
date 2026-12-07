"""Nạp checkpoint và nhận dạng ảnh dòng chữ, kèm độ tin cậy.

Tiền xử lý giống lúc chấm test (test_protocol.json): ảnh xám, cao 64 px, giữ tỷ lệ,
rộng 4..3200 px, resize bilinear, đệm trắng bên phải đến bội số 4, chuẩn hóa (x/255 - 0.5)/0.5.
CRNN giải mã CTC greedy. Các Transformer giải mã greedy với KV cache, tối đa 342 bước.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.torch_version import TorchVersion

from . import REPO_ROOT  # noqa: F401  (đặt sys.path cho src.models)
from src.models.crnn.model import CRNN
from src.models.transformer.hoang import HoangCNNTransformer
from src.models.transformer.vietocr import VietOCRTransformer

IMAGE_HEIGHT = 64
STRIDE = 4
MAX_WIDTH = 3200
MAX_DECODE_STEPS = 342


class CheckpointError(ValueError):
    """Tệp checkpoint không đọc được hoặc không đúng loại model mong đợi."""


@dataclass
class LineResult:
    text: str
    confidence: float
    finished: bool = True


@dataclass
class Recognizer:
    family: str  # crnn | hoang | vietocr
    model: torch.nn.Module
    vocab: list[str]
    info: dict = field(default_factory=dict)
    blank: int = 0
    pad: int = 0
    bos: int = 1
    eos: int = 2

    # ---------- tiền xử lý ----------
    @staticmethod
    def _resize(image: Image.Image) -> np.ndarray:
        image = image.convert("L")
        w, h = image.size
        width = min(MAX_WIDTH, max(STRIDE, round(w * IMAGE_HEIGHT / max(1, h))))
        if image.size != (width, IMAGE_HEIGHT):
            image = image.resize((width, IMAGE_HEIGHT), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8)

    def _batch(self, crops: list[Image.Image], device):
        arrays = [self._resize(c) for c in crops]
        widths = [a.shape[1] for a in arrays]
        padded = math.ceil(max(widths) / STRIDE) * STRIDE
        pixels = np.full((len(arrays), 1, IMAGE_HEIGHT, padded), 255, dtype=np.uint8)
        for i, a in enumerate(arrays):
            pixels[i, 0, :, : a.shape[1]] = a
        images = torch.from_numpy(pixels).to(device, dtype=torch.float32)
        images = images.div_(255.0).sub_(0.5).div_(0.5)
        return images, torch.tensor(widths, device=device)

    # ---------- giải mã ----------
    def _decode_ctc(self, images, widths) -> list[LineResult]:
        probs = self.model(images).float().softmax(-1)  # [T, B, C]
        best_p, best_id = probs.max(-1)
        lengths = (widths // STRIDE).clamp(min=1, max=probs.size(0)).tolist()
        results = []
        for b, length in enumerate(lengths):
            ids, ps = best_id[:length, b].tolist(), best_p[:length, b].tolist()
            chars, kept, prev = [], [], self.blank
            for token, p in zip(ids, ps):
                if token != self.blank and token != prev:
                    chars.append(self.vocab[token])
                    kept.append(p)
                prev = token
            conf = float(np.mean(kept)) if kept else float(np.mean(ps))
            results.append(LineResult("".join(chars), conf))
        return results

    def _finish_ar(self, steps_ids, steps_p, finished) -> list[LineResult]:
        ids = torch.stack(steps_ids, 1).tolist()
        ps = torch.stack(steps_p, 1).tolist()
        results = []
        for row, prow, done in zip(ids, ps, finished.tolist()):
            chars, kept = [], []
            for token, p in zip(row, prow):
                if token == self.eos:
                    kept.append(p)
                    break
                if token not in (self.pad, self.bos):
                    chars.append(self.vocab[token])
                    kept.append(p)
            conf = float(np.mean(kept)) if kept else 0.0
            results.append(LineResult("".join(chars), conf, bool(done)))
        return results

    def _step_pick(self, logits, finished):
        logits = logits.float()
        logits[:, [self.pad, self.bos]] = -torch.inf
        p, token = logits.softmax(-1).max(-1)
        token = token.masked_fill(finished, self.pad)
        return token, p

    def _decode_hoang(self, images, widths) -> list[LineResult]:
        m = self.model
        memory, allowed = m.encode(images, widths)
        memory_kvs = [layer.cross_attention.kv(memory) for layer in m.decoder]
        caches = [None] * len(m.decoder)
        token = torch.full((len(images), 1), self.bos, dtype=torch.long, device=images.device)
        finished = torch.zeros(len(images), dtype=torch.bool, device=images.device)
        steps_ids, steps_p = [], []
        for step in range(MAX_DECODE_STEPS):
            logits, caches = m.decode_step(token, step, caches, memory_kvs, allowed)
            nxt, p = self._step_pick(logits, finished)
            steps_ids.append(nxt)
            steps_p.append(p)
            finished |= nxt.eq(self.eos)
            if bool(finished.all()):
                break
            token = nxt[:, None]
        return self._finish_ar(steps_ids, steps_p, finished)

    def _decode_vietocr(self, images, widths) -> list[LineResult]:
        m = self.model
        memory, src_pad = m.encode(images, widths)
        allowed = (~src_pad)[:, None, None, :]
        layers = m.transformer.decoder.layers
        cross_kv = [m.cross_cache(memory, layer.multihead_attn) for layer in layers]
        self_kv = [None] * len(layers)
        token = torch.full((len(images), 1), self.bos, dtype=torch.long, device=images.device)
        finished = torch.zeros(len(images), dtype=torch.bool, device=images.device)
        steps_ids, steps_p = [], []
        for step in range(MAX_DECODE_STEPS):
            logits = m.cached_step(token, step, allowed, cross_kv, self_kv, MAX_DECODE_STEPS)
            nxt, p = self._step_pick(logits, finished)
            steps_ids.append(nxt)
            steps_p.append(p)
            finished |= nxt.eq(self.eos)
            if bool(finished.all()):
                break
            token = nxt.masked_fill(finished, self.pad)[:, None]
        return self._finish_ar(steps_ids, steps_p, finished)

    @torch.inference_mode()
    def recognize(self, crops: list[Image.Image], device, batch_size: int = 8) -> list[LineResult]:
        """Nhận dạng các ảnh dòng; gom ảnh có độ rộng gần nhau để giảm đệm."""
        if not crops:
            return []
        order = sorted(range(len(crops)), key=lambda i: crops[i].width / max(1, crops[i].height))
        results: list[LineResult | None] = [None] * len(crops)
        decode = {"crnn": self._decode_ctc, "hoang": self._decode_hoang,
                  "vietocr": self._decode_vietocr}[self.family]
        if self.family != "crnn":
            # Đệm trắng trong batch làm CNN của Transformer đổi đặc trưng ở mép dòng ngắn,
            # nên chạy từng dòng để kết quả không phụ thuộc dòng khác trong ảnh.
            batch_size = 1
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            images, widths = self._batch([crops[i] for i in idx], device)
            for i, r in zip(idx, decode(images, widths)):
                r.text = unicodedata.normalize("NFC", r.text)
                results[i] = r
        return results  # type: ignore[return-value]


# ---------- nạp checkpoint ----------
def _unwrap_zip(path: Path, cache_dir: Path) -> Path:
    """Drive lưu checkpoint MoE dạng best_macro_cer.zip: lấy tệp .pt bên trong nếu có."""
    if path.suffix.lower() != ".zip":
        return path
    with zipfile.ZipFile(path) as archive:
        names = [i for i in archive.infolist() if not i.is_dir()]
        if any(PurePosixPath(i.filename).name == "data.pkl" for i in names):
            return path  # Bản thân tệp là torch.save (định dạng ZIP) bị đổi đuôi.
        pts = [i for i in names if i.filename.lower().endswith(".pt")]
        if len(pts) != 1:
            raise CheckpointError(f"{path.name}: ZIP cần chứa đúng một tệp .pt, đang có {len(pts)}.")
        entry = pts[0]
        stat = path.stat()
        target = cache_dir / f"{path.stem}_{stat.st_size}_{int(stat.st_mtime)}.pt"
        if not target.is_file() or target.stat().st_size != entry.file_size:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".part")
            with archive.open(entry) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(target)
        return target


def _special_ids(vocab):
    def find(token, default):
        return vocab.index(token) if token in vocab else default
    return find("<pad>", 0), find("<sos>", 1), find("<eos>", 2)


def load_recognizer(path: Path, expected_family: str, device, cache_dir: Path | None = None) -> Recognizer:
    cache_dir = cache_dir or Path(tempfile.gettempdir()) / "ocr_vietnamese_ckpt"
    real = _unwrap_zip(path, cache_dir)
    try:
        with torch.serialization.safe_globals([TorchVersion]):
            payload = torch.load(real, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise CheckpointError(f"{path.name}: không đọc được bằng torch.load ({exc.__class__.__name__}: {exc})") from exc
    if not isinstance(payload, dict) or "vocab" not in payload:
        raise CheckpointError(f"{path.name}: không phải checkpoint OCR của nhóm (thiếu khóa 'vocab').")
    vocab = list(payload["vocab"])

    if "eval_setup" in payload:
        family = "vietocr"
    elif "model_state_dict" in payload and vocab and vocab[0] == "<blank>":
        family = "crnn"
    elif "model" in payload and ("model_config" in payload or "model" in payload.get("config", {})):
        family = "hoang"
    else:
        raise CheckpointError(f"{path.name}: không nhận ra định dạng checkpoint (khóa: {sorted(payload)[:8]}).")
    if family != expected_family:
        names = {"crnn": "CRNN", "hoang": "Transformer OCR", "vietocr": "MoE (VietOCR)"}
        raise CheckpointError(f"{path.name} là checkpoint {names[family]}, nhưng vị trí này cần {names[expected_family]}.")

    info = {"epoch": payload.get("epoch")}
    if family == "crnn":
        config = payload.get("config", {})
        for key, value in dict(input_height=IMAGE_HEIGHT, stride=STRIDE, static_mean=0.5, static_std=0.5).items():
            if key in config and config[key] != value:
                raise CheckpointError(f"{path.name}: cấu hình ảnh {key}={config[key]} khác {value}.")
        model = CRNN(len(vocab))
        model.load_state_dict(payload["model_state_dict"], strict=True)
        info["val_macro_cer"] = payload.get("macro_cer", payload.get("val_cer"))
        rec = Recognizer("crnn", model, vocab, info, blank=0)
    elif family == "hoang":
        model_cfg = payload.get("model_config") or payload["config"]["model"]
        model = HoangCNNTransformer(len(vocab), model_cfg)
        model.load_state_dict(payload["model"], strict=True)
        validation = payload.get("validation") or {}
        info["val_macro_cer"] = payload.get("macro_cer", validation.get("macro_cer"))
        pad, bos, eos = _special_ids(vocab)
        rec = Recognizer("hoang", model, vocab, info, pad=pad, bos=bos, eos=eos)
    else:
        setup = dict(payload["eval_setup"])
        model_args = setup.pop("model")
        info["experiment"] = setup.get("experiment")
        info["val_macro_cer"] = payload.get("selection_cer")
        pad, bos, eos = _special_ids(vocab)
        model = VietOCRTransformer(len(vocab), pad, bos, eos, **model_args)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        rec = Recognizer("vietocr", model, vocab, info, pad=pad, bos=bos, eos=eos)

    rec.model.eval().to(device)
    rec.info["parameters"] = sum(p.numel() for p in rec.model.parameters())
    return rec
