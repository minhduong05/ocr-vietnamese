"""Danh sách model của demo, vị trí checkpoint, detector và bộ nhớ đệm model đã nạp."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from . import REPO_ROOT
from .recognizers import CheckpointError, Recognizer, load_recognizer
from src.pipeline.detector import PaddleTextDetector, ProjectionDetector

MODES = ("printed", "handwritten")
log = logging.getLogger("ocr")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    family: str
    # Tên tệp chấp nhận trong checkpoints/<mode>/, theo thứ tự ưu tiên.
    files: dict[str, tuple[str, ...]]
    # Nguồn trên Drive của nhóm, để hướng dẫn người dùng tải đúng tệp.
    sources: dict[str, str]


SPECS: dict[str, ModelSpec] = {
    spec.id: spec
    for spec in (
        ModelSpec(
            "crnn", "CRNN (CNN + BiLSTM + CTC)", "crnn",
            {"printed": ("crnn.pt",), "handwritten": ("crnn.pt",)},
            {"printed": "DATA/checkpoints_model1_crnn/crnn_best_macro_cer.pt",
             "handwritten": "crnn_handwriting_runs/full/20261204_170456Z_caa7a9d7/best_merged.pt"},
        ),
        ModelSpec(
            "transformer", "CNN + Transformer", "hoang",
            {"printed": ("transformer.pt",), "handwritten": ("transformer.pt",)},
            {"printed": "DATA/checkpoints_model2_transformer/cnn_transformer_scratch_t4_v1/best_macro_cer.pt",
             "handwritten": "transformer_ocr_handwriting_runs/full/20261205_070959Z_e5a3aeef/best_macro_cer.pt"},
        ),
        ModelSpec(
            "moe_aux_ctc", "Transformer + MoE (Auxiliary CTC)", "vietocr",
            {"printed": ("moe_aux_ctc.pt", "moe_aux_ctc.zip")},
            {"printed": "DATA/checkpoints_model3_moe_ctc/best_macro_cer.zip"},
        ),
        ModelSpec(
            "moe_position_attention", "Transformer + MoE (Position Attention)", "vietocr",
            {"printed": ("moe_position_attention.pt", "moe_position_attention.zip")},
            {"printed": "DATA/checkpoints_model4_moe_posstionattention/best_macro_cer.zip"},
        ),
    )
}


def _load_checkpoint_config() -> dict[tuple[str, str], dict]:
    """Đọc cấu hình checkpoint chính thức trong configs/ocr_checkpoints.json nếu có."""
    config_path = REPO_ROOT / "configs" / "ocr_checkpoints.json"
    if not config_path.is_file():
        return {}
    try:
        entries = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("Không đọc được %s: %s", config_path, exc)
        return {}
    mapping: dict[tuple[str, str], dict] = {}
    for entry in entries:
        api = entry.get("api") or {}
        name, mode = api.get("name"), api.get("mode")
        if name and mode:
            mapping[(name, mode)] = {**api, "drive_path": entry.get("drive_path")}
    return mapping


CHECKPOINT_CONFIG = _load_checkpoint_config()


def checkpoint_dir() -> Path:
    return Path(os.environ.get("OCR_CHECKPOINT_DIR", REPO_ROOT / "checkpoints")).expanduser().resolve()


def pick_device() -> torch.device:
    wanted = os.environ.get("OCR_DEVICE", "auto").lower()
    if wanted == "cpu":
        return torch.device("cpu")
    if wanted.startswith("cuda") or (wanted == "auto" and torch.cuda.is_available()):
        return torch.device(wanted if wanted.startswith("cuda") else "cuda")
    return torch.device("cpu")


class ModelUnavailable(LookupError):
    pass


class DetectorUnavailable(RuntimeError):
    pass


class Registry:
    def __init__(self, max_loaded: int | None = None):
        self.device = pick_device()
        self.root = checkpoint_dir()
        self.max_loaded = max_loaded or int(os.environ.get("OCR_MAX_LOADED_MODELS", "3"))
        self._loaded: OrderedDict[tuple[str, str], Recognizer] = OrderedDict()
        self._errors: dict[tuple[str, str], str] = {}
        self._detector: PaddleTextDetector | ProjectionDetector | None = None
        self.detector_name: str = os.environ.get("OCR_DETECTOR", "paddle").strip().lower() or "paddle"
        self._lock = threading.Lock()
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    def _env_override(self, model_id: str, mode: str) -> Path | None:
        cfg = CHECKPOINT_CONFIG.get((model_id, mode))
        if not cfg:
            return None
        override = os.environ.get(cfg["env"]) or (
            os.environ.get(cfg["legacy_env"]) if cfg.get("legacy_env") else None
        )
        return Path(override).expanduser() if override else None

    def _config_candidates(self, model_id: str, mode: str) -> list[Path]:
        cfg = CHECKPOINT_CONFIG.get((model_id, mode))
        if not cfg or not cfg.get("local_path"):
            return []
        rel = Path(cfg["local_path"])
        candidates = [REPO_ROOT / rel]
        if rel.parts and rel.parts[0] == "checkpoints":
            under_root = self.root.joinpath(*rel.parts[1:])
            if under_root != candidates[0]:
                candidates.insert(0, under_root)
        return candidates

    def find_file(self, model_id: str, mode: str) -> Path | None:
        override = self._env_override(model_id, mode)
        if override is not None:
            return override if override.is_file() else None
        for candidate in self._config_candidates(model_id, mode):
            if candidate.is_file():
                return candidate
        spec = SPECS[model_id]
        for name in spec.files.get(mode, ()):
            candidate = self.root / mode / name
            if candidate.is_file():
                return candidate
        return None

    def expected_path(self, model_id: str, mode: str) -> Path | None:
        override = self._env_override(model_id, mode)
        if override is not None:
            return override
        cfg_candidates = self._config_candidates(model_id, mode)
        if cfg_candidates:
            return cfg_candidates[0]
        names = SPECS[model_id].files.get(mode)
        return self.root / mode / names[0] if names else None

    def health_models(self) -> dict[str, bool]:
        return {
            f"{spec.id}_{mode}": self.find_file(spec.id, mode) is not None
            for spec in SPECS.values()
            for mode in spec.files
        }

    def status(self) -> list[dict]:
        out = []
        for spec in SPECS.values():
            modes = {}
            for mode in MODES:
                if mode not in spec.files:
                    modes[mode] = {"available": False, "reason": "Nhóm chưa train model này cho kiểu chữ này."}
                    continue
                path = self.find_file(spec.id, mode)
                key = (spec.id, mode)
                cfg = CHECKPOINT_CONFIG.get(key)
                drive_source = (cfg.get("drive_path") if cfg else None) or spec.sources.get(mode)
                entry = {
                    "available": path is not None and key not in self._errors,
                    "expected_path": str(self.expected_path(spec.id, mode)),
                    "drive_source": drive_source,
                    "loaded": key in self._loaded,
                }
                if path is not None:
                    entry["path"] = str(path)
                if path is None:
                    entry["reason"] = f"Chưa có tệp {self.expected_path(spec.id, mode)}"
                elif key in self._errors:
                    entry["reason"] = self._errors[key]
                elif key in self._loaded:
                    entry["info"] = self._loaded[key].info
                modes[mode] = entry
            out.append({"id": spec.id, "label": spec.label, "modes": modes})
        return out

    def get_detector(self) -> PaddleTextDetector | ProjectionDetector:
        with self._lock:
            if self._detector is not None:
                return self._detector
            kind = os.environ.get("OCR_DETECTOR", "paddle").strip().lower() or "paddle"
            if kind == "projection":
                self._detector = ProjectionDetector()
                self.detector_name = "projection"
                return self._detector
            if kind not in ("paddle", "auto"):
                raise DetectorUnavailable("Đặt OCR_DETECTOR thành paddle, projection hoặc auto.")
            model_path = os.environ.get("OCR_DETECTOR_CHECKPOINT") or None
            try:
                self._detector = PaddleTextDetector(self.device, model_path)
                self.detector_name = "paddle"
                log.info("Đã nạp detector PP-OCRv6 trên %s", self.device)
                return self._detector
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                if kind == "paddle":
                    log.exception("Không nạp được detector PP-OCRv6")
                    raise DetectorUnavailable(f"Không nạp được detector PP-OCRv6: {exc}") from exc
                log.info("Dùng projection detector (chưa nạp được PP-OCRv6: %s: %s)", type(exc).__name__, exc)
                self._detector = ProjectionDetector()
                self.detector_name = "projection"
                return self._detector

    def get(self, model_id: str, mode: str) -> Recognizer:
        if model_id not in SPECS:
            raise ModelUnavailable(f"Không có model “{model_id}”. Chọn: {', '.join(SPECS)}.")
        if mode not in MODES:
            raise ModelUnavailable(f"Kiểu chữ “{mode}” không hợp lệ. Chọn printed hoặc handwritten.")
        spec = SPECS[model_id]
        if mode not in spec.files:
            label = "chữ viết tay" if mode == "handwritten" else "chữ in"
            raise ModelUnavailable(f"{spec.label} chưa có checkpoint {label}. Chọn CRNN hoặc CNN + Transformer.")
        key = (model_id, mode)
        with self._lock:
            if key in self._loaded:
                self._loaded.move_to_end(key)
                return self._loaded[key]
            path = self.find_file(model_id, mode)
            if path is None:
                cfg = CHECKPOINT_CONFIG.get(key)
                source = (cfg.get("drive_path") if cfg else None) or spec.sources.get(mode)
                raise ModelUnavailable(
                    f"Chưa có checkpoint {spec.label} ({mode}). Chạy `python scripts/fetch_api_checkpoints.py` "
                    f"hoặc tải “{source}” từ Drive của nhóm và lưu thành {self.expected_path(model_id, mode)}."
                )
            log.info("Đang nạp %s (%s) từ %s", model_id, mode, path)
            started = time.perf_counter()
            try:
                rec = load_recognizer(path, spec.family, self.device, self.root / ".cache")
            except CheckpointError as exc:
                self._errors[key] = str(exc)
                raise ModelUnavailable(str(exc)) from exc
            log.info(
                "Đã nạp %s (%s) trong %.1f giây, %s tham số",
                model_id, mode, time.perf_counter() - started, f"{rec.info['parameters']:,}",
            )
            self._errors.pop(key, None)
            self._loaded[key] = rec
            while len(self._loaded) > self.max_loaded:
                self._loaded.popitem(last=False)
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            return rec

    def _infer(self, image: Image.Image, model_id: str, mode: str):
        rec = self.get(model_id, mode)
        detector = self.get_detector()
        t0 = time.perf_counter()
        # Trên GPU nhận dạng từng dòng: mỗi lần tính ngắn, tránh bị Windows (TDR) ngắt khi card
        # vừa vẽ màn hình vừa chạy CUDA. Trên CPU gom 8 dòng một lô cho nhanh.
        batch = 1 if self.device.type == "cuda" else 8
        with self._lock:  # Một yêu cầu suy luận mỗi lúc: đủ cho demo, tránh tranh RAM/VRAM.
            regions = detector.detect(image)
            t1 = time.perf_counter()
            log.info("Tách được %d dòng (%s), bắt đầu nhận dạng bằng %s", len(regions), self.detector_name, model_id)
            results = rec.recognize([r.image for r in regions], self.device, batch) if regions else []
            if self.device.type == "cuda":
                torch.cuda.synchronize()  # Lỗi CUDA báo trễ: buộc lộ ra ngay trong yêu cầu này.
            t2 = time.perf_counter()
        return rec, regions, results, t0, t1, t2

    def _is_cuda_failure(self, exc: Exception) -> bool:
        return self.device.type == "cuda" and (
            type(exc).__name__ == "AcceleratorError"
            or "CUDA error" in str(exc)
            or "CUDA out of memory" in str(exc)
        )

    def _fall_back_to_cpu(self, exc: Exception) -> None:
        log.error(
            "GPU lỗi (%s: %s). Chuyển sang CPU cho tới khi khởi động lại backend.",
            type(exc).__name__, str(exc).splitlines()[0],
        )
        with self._lock:
            self.device = torch.device("cpu")
            self._loaded.clear()  # Bỏ model trên GPU; không gọi thêm lệnh CUDA nào vì phiên đã hỏng.
            self._detector = None
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    def run(self, image: Image.Image, model_id: str, mode: str) -> dict:
        try:
            rec, regions, results, t0, t1, t2 = self._infer(image, model_id, mode)
        except Exception as exc:  # noqa: BLE001
            if not self._is_cuda_failure(exc):
                raise
            # Phiên CUDA đã hỏng (thường do Windows TDR ngắt tác vụ GPU chạy quá ~2 giây):
            # mọi lệnh GPU sau đó đều lỗi, nên chuyển hẳn sang CPU và chạy lại yêu cầu này.
            self._fall_back_to_cpu(exc)
            rec, regions, results, t0, t1, t2 = self._infer(image, model_id, mode)
        lines = [
            {
                "id": f"line-{i + 1}",
                "polygon": [[int(x), int(y)] for x, y in region.polygon],
                "text": r.text,
                "confidence": round(max(0.0, min(1.0, r.confidence)), 4),
                "finished": r.finished,
                "no_eos": not r.finished,
            }
            for i, (region, r) in enumerate(zip(regions, results, strict=True))
        ]
        text = "\n".join(line["text"] for line in lines)
        epoch = rec.info.get("epoch")
        stage = "full" if mode == "handwritten" else "original"
        version = f"{stage}-epoch-{epoch}" if epoch is not None else None
        return {
            "image": {"width": image.width, "height": image.height},
            "lines": lines,
            "text": text,
            "timing": {
                "detection_ms": round((t1 - t0) * 1000),
                "recognition_ms": round((t2 - t1) * 1000),
                "total_ms": round((t2 - t0) * 1000),
            },
            "model": {
                "id": f"{model_id}_{mode}",
                "name": model_id,
                "mode": mode,
                "version": version,
            },
            "device": str(self.device),
            "detector": self.detector_name,
        }
