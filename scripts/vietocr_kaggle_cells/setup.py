from time import monotonic

SESSION_START = monotonic()

import copy
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import zipfile
from contextlib import nullcontext
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm

# Điền đường dẫn nhìn thấy trong Add Input nếu tự dò tìm nhiều kết quả.
MODE = "train"  # "check", "smoke", "train" hoặc "test".
EXPERIMENT = "baseline"
INPUT_ROOT = Path("/kaggle/input")
SPLIT_DIR = None  # Ví dụ Path("/kaggle/input/.../stage1_printed_splits").
IMAGE_SOURCE = None  # Đường dẫn tới ocr_dataset.zip hoặc thư mục chứa vi_00, en_00, ...
OUTPUT = Path("/kaggle/working") / {
    "baseline": "vietocr_b_moe_gray64_ema",
    "position_attention": "vietocr_b_moe_position_attention",
    "aux_ctc": "vietocr_b_moe_aux_ctc",
}[EXPERIMENT]
SCRATCH = Path("/kaggle/temp/vietocr_b")
RESUME_DIR = None  # Thư mục output cũ đã gắn bằng Add Input, chứa last.pt và best_macro_cer.pt.
TEST_CHECKPOINT = None  # Với MODE="test", có thể điền đường dẫn tới best_macro_cer.pt.
COPY_ZIP_TO_SCRATCH = True

SESSION_HOURS = 9
FINAL_BUFFER_MINUTES = 20
PERIODIC_SAVE_MINUTES = 15 if EXPERIMENT == "position_attention" else 30
FIRST_VALIDATION_RESERVE_MINUTES = 30
MAX_EPOCHS = None  # None dùng giới hạn thời gian và early stopping.
MIN_DELTA = 0.03  # Điểm phần trăm Macro-CER.
EARLY_PATIENCE = 5
LR_PATIENCE = 1  # ReduceLROnPlateau giảm sau 2 epoch chững.
VAL_PER_DOMAIN = 1536  # 0 để dùng toàn bộ validation.
MAX_LR = 3e-4
MIN_LR = 3e-6
WARMUP_UPDATES = 500
WEIGHT_DECAY = 1e-4
PREFIX_MASK = 0.05
LABEL_SMOOTHING = 0.1
MOE_AUX_WEIGHT = 0.01
ROUTER_Z_WEIGHT = 0.001
CTC_WEIGHT = 0.2 if EXPERIMENT == "aux_ctc" else 0.0
EMA_DECAY = 0.999
EMA_INTERVAL = 8
GRAD_CLIP = 5.0
SEED = 42
TRAIN_BATCH = 96
EVAL_BATCH = 96
WORKERS = min(4, max(0, len(os.sched_getaffinity(0)) - 1)) if hasattr(os, "sched_getaffinity") else 0
IMAGE_HEIGHT = 64
IMAGE_STRIDE = 4
IMAGE_MEAN, IMAGE_STD = 0.5, 0.5
TRAIN_MAX_WIDTH = 2240
EVAL_MAX_WIDTH = 3200
MAX_DECODE_STEPS = 342  # Bao gồm bước sinh EOS.
MODEL_ARGS = dict(d_model=256, heads=8, encoder_layers=6, decoder_layers=6,
                  ff_dim=2048, max_positions=1024, num_experts=3,
                  in_channels=1, collapse_height=True)
if EXPERIMENT == "position_attention":
    MODEL_ARGS["position_decoder_layer"] = 6

assert MODE in {"check", "smoke", "train", "test"}
assert (CTC_WEIGHT > 0) if EXPERIMENT == "aux_ctc" else CTC_WEIGHT == 0
assert SESSION_HOURS * 60 > FINAL_BUFFER_MINUTES > 0
assert 0 < FIRST_VALIDATION_RESERVE_MINUTES < SESSION_HOURS * 60 - FINAL_BUFFER_MINUTES
assert MIN_DELTA >= 0 and EARLY_PATIENCE > LR_PATIENCE + 1
assert 0 < MIN_LR < MAX_LR and WARMUP_UPDATES > 0 and PERIODIC_SAVE_MINUTES > 0
assert MAX_EPOCHS is None or MAX_EPOCHS >= 1
assert min(TRAIN_BATCH, EVAL_BATCH, MAX_DECODE_STEPS) > 0 and VAL_PER_DOMAIN >= 0
assert 0 <= PREFIX_MASK <= 1 and 0 <= LABEL_SMOOTHING < 1
assert min(MOE_AUX_WEIGHT, ROUTER_Z_WEIGHT) >= 0 and MODEL_ARGS["num_experts"] >= 2
assert 0 < EMA_DECAY < 1 and EMA_INTERVAL >= 1
assert IMAGE_HEIGHT % 16 == 0 and MODEL_ARGS["d_model"] % MODEL_ARGS["heads"] == 0
assert all(width >= IMAGE_STRIDE and width % IMAGE_STRIDE == 0 for width in (TRAIN_MAX_WIDTH, EVAL_MAX_WIDTH))
assert max(MAX_DECODE_STEPS, max(TRAIN_MAX_WIDTH, EVAL_MAX_WIDTH) // IMAGE_STRIDE) <= MODEL_ARGS["max_positions"]

print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | CUDA build {torch.version.cuda}")
DEVICE = torch.device("cpu")
if MODE != "check":
    if not torch.cuda.is_available():
        raise RuntimeError("Hãy chọn GPU trong Session options của Kaggle.")
    DEVICE = torch.device("cuda", 0)
    gpu = torch.cuda.get_device_properties(DEVICE)
    print(f"GPU {gpu.name} | {gpu.total_memory / 2**30:.1f} GiB | compute capability {gpu.major}.{gpu.minor}")
    if "RTX PRO 6000" not in gpu.name.upper() or gpu.total_memory < 85 * 2**30:
        raise RuntimeError("Notebook này đặt batch cho RTX PRO 6000 96 GB. Kiểm tra Accelerator.")
    try:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("GPU runtime thiếu hỗ trợ BF16.")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probe = torch.ones((32, 32), device=DEVICE)
            probe = probe @ probe
        torch.cuda.synchronize()
    except RuntimeError as exc:
        raise RuntimeError("Kiểm tra Docker image có PyTorch hỗ trợ Blackwell SM120 (ví dụ CUDA 12.8+).") from exc

if Path("/dev/shm").is_dir():
    shared_bytes = shutil.disk_usage("/dev/shm").free
    max_batch_bytes = IMAGE_HEIGHT * (TRAIN_BATCH * TRAIN_MAX_WIDTH + EVAL_BATCH * EVAL_MAX_WIDTH)
    WORKERS = min(WORKERS, shared_bytes // (2 * max_batch_bytes))

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.allow_tf32 = True
if DEVICE.type == "cuda" and EXPERIMENT == "position_attention":
    # Keep BF16 GEMM reductions in FP32 for this variant.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cudnn.benchmark = False  # Chiều rộng đổi theo batch.
torch.set_num_threads(1)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEADLINE = SESSION_START + (SESSION_HOURS * 60 - FINAL_BUFFER_MINUTES) * 60
if MODE != "check":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f"Số worker {WORKERS} | BF16 | dừng làm việc sau {(DEADLINE-SESSION_START)/3600:.2f} giờ")
