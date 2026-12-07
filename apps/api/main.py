"""HTTP entry point for the Vietnamese OCR demo."""

import logging
from dataclasses import dataclass
from functools import lru_cache
from json import loads
from os import getenv
from pathlib import Path
from pickle import UnpicklingError
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.pipeline.detector import PaddleTextDetector, PageTooLarge, Point, ProjectionDetector, open_page
from src.pipeline.recognizer import LineRecognizer, ModelName


app = FastAPI(title="OCR tiếng Việt")
logger = logging.getLogger(__name__)
origins = getenv("OCR_WEB_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins.split(",") if origin.strip()],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_UPLOAD = 10 * 1024 * 1024
inference_lock = Lock()
OcrMode = Literal["printed", "handwritten"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: ModelName
    mode: OcrMode
    label: str
    env: str
    local_path: str
    legacy_env: str | None = None

    @property
    def path(self) -> Path:
        override = getenv(self.env) or (getenv(self.legacy_env) if self.legacy_env else None)
        return Path(override).expanduser() if override else REPO_ROOT / self.local_path


MODEL_SPECS = tuple(
    ModelSpec(**entry["api"])
    for entry in loads((REPO_ROOT / "configs" / "ocr_checkpoints.json").read_text(encoding="utf-8"))
)
MODELS_BY_SELECTION = {(spec.mode, spec.name): spec for spec in MODEL_SPECS}


class ImageSize(BaseModel):
    width: int
    height: int


class OcrLine(BaseModel):
    id: str
    polygon: tuple[Point, Point, Point, Point]
    text: str
    confidence: float = Field(ge=0, le=1)
    no_eos: bool


class OcrTiming(BaseModel):
    detection_ms: int
    recognition_ms: int
    total_ms: int


class ModelInfo(BaseModel):
    id: str
    name: ModelName
    mode: OcrMode
    version: str


class OcrResponse(BaseModel):
    image: ImageSize
    lines: list[OcrLine]
    text: str
    timing: OcrTiming
    model: ModelInfo


def ocr_device() -> torch.device:
    return torch.device(getenv("OCR_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))


@lru_cache(maxsize=1)
def get_detector() -> PaddleTextDetector | ProjectionDetector:
    kind = getenv("OCR_DETECTOR", "paddle")
    if kind == "projection":
        return ProjectionDetector()
    if kind != "paddle":
        raise HTTPException(status_code=503, detail="Đặt OCR_DETECTOR thành paddle hoặc projection.")
    try:
        return PaddleTextDetector(ocr_device(), getenv("OCR_DETECTOR_CHECKPOINT") or None)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logger.exception("Cannot load PP-OCRv6 detector")
        raise HTTPException(status_code=503, detail="Không nạp được detector PP-OCRv6.") from exc


@lru_cache(maxsize=len(MODEL_SPECS))
def get_recognizer(spec: ModelSpec) -> LineRecognizer:
    path = spec.path
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"Thiếu checkpoint {spec.id}. Cấu hình {spec.env}.")
    try:
        return LineRecognizer(spec.name, path, ocr_device(), fine_tuned=spec.mode == "handwritten")
    except (OSError, ValueError, KeyError, RuntimeError, UnpicklingError, EOFError) as exc:
        logger.exception("Cannot load checkpoint for %s", spec.id)
        raise HTTPException(status_code=503, detail=f"Không nạp được checkpoint {spec.id}.") from exc


@app.get("/health")
def health():
    return {"models": {spec.id: spec.path.is_file() for spec in MODEL_SPECS}}


class ModelOption(BaseModel):
    id: str
    name: ModelName
    mode: OcrMode
    label: str
    available: bool


@app.get("/api/v1/models", response_model=list[ModelOption])
def list_models():
    return [
        ModelOption(id=spec.id, name=spec.name, mode=spec.mode, label=spec.label, available=spec.path.is_file())
        for spec in MODEL_SPECS
    ]


@app.post("/api/v1/ocr", response_model=OcrResponse)
def ocr(
    image: Annotated[UploadFile, File()],
    mode: Annotated[OcrMode, Form()],
    model: Annotated[ModelName, Form()],
):
    tick = perf_counter()
    if image.size is not None and image.size > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="Ảnh vượt quá 10 MB.")
    try:
        page = open_page(image.file)
    except (Image.DecompressionBombError, PageTooLarge) as exc:
        raise HTTPException(status_code=413, detail="Ảnh vượt quá 20 triệu pixel.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Hãy tải ảnh JPG, PNG, WEBP hoặc BMP hợp lệ.") from exc

    spec = MODELS_BY_SELECTION[mode, model]
    with inference_lock:
        recognizer = get_recognizer(spec)
        detector = get_detector()
        detection_started = perf_counter()
        regions = detector.detect(page)
        detected = perf_counter()
        predictions = recognizer.recognize([region.image for region in regions])
    recognized = perf_counter()
    lines = [
        {
            "id": f"line-{index}",
            "polygon": region.polygon,
            "text": prediction.text,
            "confidence": prediction.confidence,
            "no_eos": prediction.no_eos,
        }
        for index, (region, prediction) in enumerate(zip(regions, predictions, strict=True), start=1)
    ]
    text = "\n".join(line["text"] for line in lines)
    return {
        "image": {"width": page.width, "height": page.height},
        "lines": lines,
        "text": text,
        "timing": {
            "detection_ms": round((detected - detection_started) * 1000),
            "recognition_ms": round((recognized - detected) * 1000),
            "total_ms": round((perf_counter() - tick) * 1000),
        },
        "model": {"id": spec.id, "name": model, "mode": mode, "version": recognizer.version},
    }
