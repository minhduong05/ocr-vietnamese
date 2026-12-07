"""Backend FastAPI: nhận ảnh đoạn văn, tách dòng, nhận dạng bằng checkpoint của nhóm.

Chạy (trong thư mục apps/api):
    uvicorn main:app --port 8000
Xem apps/api/README.md để biết cách đặt checkpoint.
Nhật ký nằm trong apps/api/logs/: api.log (mỗi yêu cầu, lỗi Python) và crash.log
(vị trí lỗi khi Python bị tắt đột ngột, ví dụ lỗi bộ nhớ trong thư viện PyTorch).
"""

import faulthandler
import io
import logging
import os
import platform
import sys
import time
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

from ocr_service.registry import Registry, ModelUnavailable, SPECS

MAX_UPLOAD_MB = 15

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
_crash_file = open(LOG_DIR / "crash.log", "a", encoding="utf-8", buffering=1)
_crash_file.write(f"\n===== khởi động {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
faulthandler.enable(file=_crash_file, all_threads=True)

log = logging.getLogger("ocr")
log.setLevel(logging.INFO)
if not log.handlers:
    _fh = logging.FileHandler(LOG_DIR / "api.log", encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_fh)
    _sh = logging.StreamHandler(sys.stderr)
    _sh.setFormatter(logging.Formatter("OCR:      %(message)s"))
    log.addHandler(_sh)

app = FastAPI(title="OCR tiếng Việt - Nhóm 11", version="1.0")
origins = [o.strip() for o in os.environ.get(
    "OCR_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

registry = Registry()
log.info("Python %s | torch %s | %s | thiết bị %s | checkpoint %s | CORS %s",
         platform.python_version(), torch.__version__, platform.platform(), registry.device,
         registry.root, origins)


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "device": str(registry.device), "checkpoint_dir": str(registry.root)}


@app.get("/api/v1/models")
def models():
    return {"device": str(registry.device), "checkpoint_dir": str(registry.root), "models": registry.status()}


@app.post("/api/v1/ocr")
async def ocr(image: UploadFile = File(...), mode: str = Form("printed"), model: str = Form("crnn")):
    data = await image.read()
    log.info("Nhận ảnh %s (%d KB), model=%s, mode=%s", image.filename, len(data) // 1024, model, mode)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Ảnh vượt {MAX_UPLOAD_MB} MB.")
    try:
        picture = Image.open(io.BytesIO(data))
        picture = ImageOps.exif_transpose(picture).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Không đọc được ảnh. Hãy gửi JPG, PNG, WEBP hoặc BMP.")
    if model not in SPECS:
        raise HTTPException(400, f"Không có model “{model}”. Chọn: {', '.join(SPECS)}.")
    try:
        # Chạy model ngoài event loop để server vẫn trả lời /health khi đang nhận dạng.
        result = await run_in_threadpool(registry.run, picture, model, mode)
    except ModelUnavailable as exc:
        log.warning("Model chưa dùng được: %s", exc)
        raise HTTPException(409, str(exc))
    except Exception as exc:  # noqa: BLE001
        # Trả lỗi qua HTTPException để phản hồi vẫn có header CORS và web hiện đúng nội dung lỗi.
        log.exception("Lỗi khi nhận dạng")
        raise HTTPException(500, f"Lỗi khi nhận dạng: {exc.__class__.__name__}: {exc}. "
                                 f"Chi tiết trong apps/api/logs/api.log.")
    log.info("Xong %d dòng trong %d ms trên %s", len(result["lines"]), result["timing"]["total_ms"],
             result["device"])
    return result
