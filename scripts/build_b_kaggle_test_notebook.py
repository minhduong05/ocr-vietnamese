"""Build standalone notebooks for testing OCR checkpoints on Kaggle or Colab."""

import argparse
from pprint import pformat

import nbformat as nbf

from scripts.build_b_vietocr_kaggle_notebook import SOURCE, VARIANTS
from scripts.build_transformer_notebooks import NOTEBOOKS, inline_source


OUTPUT = NOTEBOOKS / "Pipeline B - Compare Aux CTC and Position Attention - Kaggle Offline.ipynb"
FOUR_OUTPUT = NOTEBOOKS / "Compare 4 OCR Models - Kaggle Offline.ipynb"
COLAB_OUTPUT = NOTEBOOKS / "Test 4 OCR Models - Colab T4.ipynb"
VIETOCR_NAMES = {"aux_ctc": "Auxiliary CTC", "position_attention": "Position Attention"}
REFERENCE_NAMES = {"crnn": "CRNN", "hoang_transformer": "Model 2 của Hoàng"}
REFERENCE_LAYOUTS = {
    "crnn": ("crnn_best_macro_cer.pt", "checkpoints_model1_crnn/crnn_best_macro_cer.pt"),
    "hoang_transformer": ("hoang_best_macro_cer.pt", "cnn_transformer_scratch_t4_v1/best_macro_cer.pt",
                          "checkpoints_model2_transformer/cnn_transformer_scratch_t4_v1/best_macro_cer.pt"),
}

COMMON_IMPORTS = '''from time import monotonic
import csv
import hashlib
import json
import math
import os
import random
import shutil
import zipfile
from contextlib import nullcontext
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from IPython.display import Markdown, display
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm
'''

SETUP = COMMON_IMPORTS + '''
SESSION_START = monotonic()
# Dán Copy path của file best khi cần chọn thủ công.
CHECKPOINTS = __CHECKPOINTS__
RUN_EXTERNAL_TEST = True
EXTERNAL_SOURCE = None  # Copy path của external_ocr_test_25k.zip hoặc thư mục chứa ext_test_all.txt.
INPUT_ROOT = Path("/kaggle/input")
SPLIT_DIR = None
IMAGE_SOURCE = None
OUTPUT = Path("/kaggle/working/vietocr_b_test_comparison")
ORGANIZE_BY_DATASET = False
SCRATCH = Path("/kaggle/temp/vietocr_b_test")
COPY_ZIP_TO_SCRATCH = True

EVAL_BATCH = 96
WORKERS = min(4, max(0, len(os.sched_getaffinity(0)) - 1)) if hasattr(os, "sched_getaffinity") else 0
SEED = 42
IMAGE_HEIGHT = 64
IMAGE_STRIDE = 4
IMAGE_MEAN, IMAGE_STD = 0.5, 0.5
EVAL_MAX_WIDTH = 3200
MAX_DECODE_STEPS = 342
MODE, EXPERIMENT = "test", "comparison"
DEADLINE = SESSION_START + (9 * 60 - 20) * 60

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("Chọn GPU hỗ trợ BF16 trong Session options, ví dụ RTX PRO 6000.")
DEVICE = torch.device("cuda", 0)
EVAL_DTYPE = torch.bfloat16
SMOKE_ONLY = False
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.set_num_threads(1)
torch.manual_seed(SEED)
if Path("/dev/shm").is_dir():
    batch_bytes = IMAGE_HEIGHT * EVAL_BATCH * EVAL_MAX_WIDTH
    WORKERS = min(WORKERS, shutil.disk_usage("/dev/shm").free // (2 * batch_bytes))
OUTPUT.mkdir(parents=True, exist_ok=True)
print(f"GPU {torch.cuda.get_device_name(DEVICE)} | BF16 | batch {EVAL_BATCH} | workers {WORKERS}")
'''

COLAB_SETUP = COMMON_IMPORTS + '''from datetime import datetime
from zoneinfo import ZoneInfo
from google.colab import drive


def resolve_data_root(my_drive, override):
    vocab_path = Path("stage1_printed_splits/vocab_stage1.json")
    if override is not None:
        chosen = Path(override)
        candidates = (chosen, chosen / "DATA")
    else:
        candidates = (my_drive / "OCR_DATA", my_drive / "OCR_DATA" / "DATA",
                      my_drive / "Hoc_sau_project" / "DATA", my_drive / "DATA")
    for path in candidates:
        if (path / vocab_path).is_file():
            return path
    checked = "\\n".join(f"- {path} ({'có thư mục' if path.is_dir() else 'không thấy thư mục'})"
                         for path in candidates)
    raise FileNotFoundError(
        "Colab chưa thấy thư mục DATA của nhóm trên Google Drive đang được gắn.\\n"
        "Thêm lối tắt tới DATA vào My Drive của đúng tài khoản và đặt tên OCR_DATA, "
        "hoặc điền DATA_ROOT theo đường dẫn trong bảng Files của Colab.\\n"
        "Tệp nhận diện là stage1_printed_splits/vocab_stage1.json. Các đường dẫn đã kiểm tra:\\n"
        + checked
    )


def best_in(folder):
    tensor_file = folder / "best_macro_cer.pt"
    archive_file = folder / "best_macro_cer.zip"
    return tensor_file if tensor_file.is_file() or not archive_file.is_file() else archive_file


MY_DRIVE = Path("/content/drive/MyDrive")
if not MY_DRIVE.is_dir():
    drive.mount("/content/drive")

DATA_ROOT = None  # None dùng lối tắt OCR_DATA hoặc dò các thư mục quen thuộc trong My Drive.
EVAL_BATCH = None  # T4 mặc định 16, L4 mặc định 32, A100 mặc định 64.
SMOKE_ONLY = False  # True để thử cả bốn model trên một batch rộng ở mỗi tập.

DATA_ROOT = resolve_data_root(MY_DRIVE, DATA_ROOT)
CHECKPOINTS = {
    "crnn": DATA_ROOT / "checkpoints_model1_crnn/crnn_best_macro_cer.pt",
    "hoang_transformer": DATA_ROOT / "checkpoints_model2_transformer/cnn_transformer_scratch_t4_v1/best_macro_cer.pt",
    "aux_ctc": best_in(DATA_ROOT / "checkpoints_model3_moe_ctc"),
    "position_attention": best_in(DATA_ROOT / "checkpoints_model4_moe_posstionattention"),
}
SPLIT_DIR = DATA_ROOT / "stage1_printed_splits"
IMAGE_SOURCE = DATA_ROOT / "ocr_dataset.zip"
EXTERNAL_SOURCE = DATA_ROOT / "external_ocr_test_25k.zip"
RUN_EXTERNAL_TEST = True
INPUT_ROOT = DATA_ROOT
SCRATCH = Path("/content/ocr_four_model_cache")
COPY_ZIP_TO_SCRATCH = not SMOKE_ONLY
stamp = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%Y%m%d_%H%M%S_%f")
OUTPUT = DATA_ROOT / "OCR_eval_4_models" / stamp
ORGANIZE_BY_DATASET = True

required = {"split Stage 1": SPLIT_DIR / "vocab_stage1.json", "ZIP ảnh Stage 1": IMAGE_SOURCE, **CHECKPOINTS}
missing = [f"{label}: {path}" for label, path in required.items() if not Path(path).is_file()]
if RUN_EXTERNAL_TEST and EXTERNAL_SOURCE is not None and not Path(EXTERNAL_SOURCE).exists():
    missing.append(f"External OCR 25k: {EXTERNAL_SOURCE}")
if missing:
    raise FileNotFoundError("Kiểm tra lối tắt OCR_DATA và các tệp sau:\\n" + "\\n".join(missing))

if not torch.cuda.is_available():
    raise RuntimeError("Chọn GPU trong Thời gian chạy của Colab, ví dụ T4, L4 hoặc A100.")
DEVICE = torch.device("cuda", 0)
gpu = torch.cuda.get_device_properties(DEVICE)
gpu_gib = gpu.total_memory / 2**30
EVAL_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
if EVAL_BATCH is None:
    EVAL_BATCH = 64 if gpu_gib >= 38 else 32 if gpu_gib >= 18 else 16
if not isinstance(EVAL_BATCH, int) or EVAL_BATCH < 1:
    raise ValueError("EVAL_BATCH phải là số nguyên dương.")

SEED = 42
IMAGE_HEIGHT = 64
IMAGE_STRIDE = 4
IMAGE_MEAN, IMAGE_STD = 0.5, 0.5
EVAL_MAX_WIDTH = 3200
MAX_DECODE_STEPS = 342
MODE, EXPERIMENT = "test", "comparison"
DEADLINE = math.inf
WORKERS = min(4, max(0, len(os.sched_getaffinity(0)) - 1)) if hasattr(os, "sched_getaffinity") else 0
if Path("/dev/shm").is_dir():
    batch_bytes = IMAGE_HEIGHT * EVAL_BATCH * EVAL_MAX_WIDTH
    WORKERS = min(WORKERS, shutil.disk_usage("/dev/shm").free // (2 * batch_bytes))
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.allow_tf32 = gpu.major >= 8
torch.backends.cudnn.benchmark = False
if EVAL_DTYPE == torch.float16:
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
else:
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
with torch.autocast("cuda", dtype=EVAL_DTYPE):
    probe = torch.ones((32, 32), device=DEVICE)
    probe = probe @ probe
torch.cuda.synchronize()
del probe
torch.set_num_threads(1)
torch.manual_seed(SEED)
try:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    probe_file = OUTPUT.parent / f".write_probe_{stamp}"
    probe_file.write_text("ok", encoding="utf-8")
    probe_file.unlink()
    if not SMOKE_ONLY:
        OUTPUT.mkdir(exist_ok=True)
except OSError as exc:
    raise OSError(f"Chưa ghi được vào {OUTPUT.parent}. Kiểm tra quyền chỉnh sửa trên Drive của nhóm.") from exc
precision = "BF16" if EVAL_DTYPE == torch.bfloat16 else "FP16"
print(f"GPU {gpu.name} | {gpu_gib:.1f} GiB | {precision} | batch {EVAL_BATCH} | workers {WORKERS}")
print(f"Dữ liệu {DATA_ROOT}")
print(f"Đã thử quyền ghi Drive nhóm | Kết quả {OUTPUT}")
'''

EXTERNAL = r'''EXTERNAL_DOMAINS = ("vi", "en", "random")
EXTERNAL_CONDITIONS = ("clean", "real_degraded")


def find_external_source():
    if EXTERNAL_SOURCE is not None:
        return Path(EXTERNAL_SOURCE)
    candidates = []
    for directory, folders, files in os.walk(INPUT_ROOT):
        root = Path(directory)
        if root == INPUT_ROOT:
            folders[:] = [name for name in folders if name not in {"competitions", "models", "notebooks"}]
        if IMAGE_FOLDERS.issubset(folders):
            folders[:] = [name for name in folders if name not in IMAGE_FOLDERS]
        if "external_ocr_test_25k.zip" in files:
            candidates.append(root / "external_ocr_test_25k.zip")
        if "ext_test_all.txt" in files:
            candidates.append(root)
            folders[:] = [name for name in folders if name not in EXTERNAL_DOMAINS]
    if not candidates:
        raise FileNotFoundError("Gắn Dataset chứa external_ocr_test_25k.zip hoặc đặt EXTERNAL_SOURCE theo Copy path.")
    return choose(sorted(candidates), "EXTERNAL_SOURCE")


def parse_external_tsv(name, contents):
    rows = {}
    for index, line in enumerate(contents.decode("utf-8-sig").splitlines(), 1):
        relative, sep, text = line.partition("\t")
        path = PurePosixPath(relative)
        if (not sep or not text.strip() or "\t" in text or "\\" in relative or path.is_absolute()
                or len(path.parts) != 2 or path.parts[0] not in EXTERNAL_DOMAINS
                or ".." in path.parts or path.as_posix() != relative or relative in rows):
            raise ValueError(f"Nhãn External không hợp lệ ở {name}:{index}.")
        rows[relative] = text
    if not rows:
        raise ValueError(f"Manifest External rỗng: {name}.")
    return rows


class ExternalLineDataset(LineDataset):
    def __init__(self, rows, source, prefix):
        super().__init__(rows, EVAL_MAX_WIDTH)
        self.source = source
        self.prefix = prefix
        self.is_archive = source.is_file()

    def __getitem__(self, idx):
        path, text, domain = self.rows[idx]
        if self.is_archive:
            if self.reader is None:
                self.reader = zipfile.ZipFile(self.source)
            stream = self.reader.open(self.prefix + path)
        else:
            stream = (self.source / path).open("rb")
        with stream, Image.open(stream) as image:
            pixels = resize_stage1(image, self.max_width)
        return pixels, [], path, text, domain  # Greedy dùng ảnh; metric dùng nhãn gốc.


def prepare_external():
    source = find_external_source()
    if not source.exists():
        raise FileNotFoundError(f"EXTERNAL_SOURCE không tồn tại: {source}")
    prefix = ""
    with zipfile.ZipFile(source) if source.is_file() else nullcontext() as archive:
        if archive is not None:
            entries = [item.filename for item in archive.infolist() if not item.is_dir()]
            members = set(entries)
            if len(entries) != len(members):
                raise ValueError(f"Có tệp trùng tên trong ZIP External: {source}")
            manifest = choose(sorted(name for name in members if PurePosixPath(name).name == "ext_test_all.txt"),
                              "gốc của ZIP External")
            prefix = manifest.removesuffix("ext_test_all.txt")
        groups = {}
        for group in ("all", *EXTERNAL_DOMAINS, *EXTERNAL_CONDITIONS):
            filename = f"ext_test_{group}.txt"
            contents = archive.read(prefix + filename) if archive is not None else (source / filename).read_bytes()
            groups[group] = parse_external_tsv(filename, contents)
        all_rows = groups["all"]
        missing = ([path for path in all_rows if prefix + path not in members] if archive is not None
                   else find_missing_in_tree(source, all_rows))
        if missing:
            raise FileNotFoundError(f"Thiếu {len(missing):,} ảnh External. Ví dụ: {missing[:5]}")

    for partition in (EXTERNAL_DOMAINS, EXTERNAL_CONDITIONS):
        merged = {path: text for group in partition for path, text in groups[group].items()}
        if merged != all_rows or sum(len(groups[group]) for group in partition) != len(all_rows):
            raise ValueError(f"Manifest External {partition} phải phủ đúng tập all và khớp nhãn.")
    for domain in EXTERNAL_DOMAINS:
        if any(not path.startswith(domain + "/") for path in groups[domain]):
            raise ValueError(f"Manifest External {domain} có ảnh thuộc miền khác.")

    rows = [(path, text, path.split("/", 1)[0]) for path, text in all_rows.items()]
    subsets = {group: set(groups[group]) for group in EXTERNAL_CONDITIONS}
    print(f"External OCR | {len(rows):,} dòng từ {source}", flush=True)
    print(" | ".join(f"{group}: {len(groups[group]):,}" for group in (*EXTERNAL_DOMAINS, *EXTERNAL_CONDITIONS)),
          flush=True)
    image_source = stage_archive(source) if source.is_file() else source
    return ExternalLineDataset(rows, image_source, prefix), subsets
'''

EVALUATE = '''EVAL_SETTINGS = dict(image_height=IMAGE_HEIGHT, image_mode="L", resize="bilinear",
                     white_pad_stride=IMAGE_STRIDE, mean=IMAGE_MEAN, std=IMAGE_STD,
                     max_width=EVAL_MAX_WIDTH, max_decode_steps=MAX_DECODE_STEPS)
METRIC_KEYS = ("cer", "wer", "exact_match", "no_eos")


def find_checkpoint(variant):
    explicit = CHECKPOINTS[variant]
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"CHECKPOINTS[{variant!r}] không tồn tại: {path}")
        return path
    bases = ("notebooks/*/*", "datasets/*/*", "*")
    candidates = sorted({path for base in bases for target in CHECKPOINT_LAYOUTS[variant]
                         for path in INPUT_ROOT.glob(f"{base}/{target}") if path.is_file()})
    if len(candidates) != 1:
        raise FileNotFoundError(f"Tìm thấy {len(candidates)} checkpoint {MODEL_NAMES[variant]}: {candidates}. "
                                f"Gắn output và điền Copy path vào CHECKPOINTS[{variant!r}].")
    return candidates[0]


def unpack_checkpoint(path, variant):
    if path.suffix.lower() != ".zip":
        return path, None
    with zipfile.ZipFile(path) as archive:
        entries = [entry for entry in archive.infolist() if not entry.is_dir()]
        matches = [entry for entry in entries if PurePosixPath(entry.filename).name == "best_macro_cer.pt"]
        if not matches and any(PurePosixPath(entry.filename).name == "data.pkl" for entry in entries):
            # torch.save produces a ZIP container. This also supports a .pt renamed to .zip.
            return stage_archive(path), None
        if len(matches) != 1:
            raise ValueError(f"ZIP checkpoint cần đúng một tệp best_macro_cer.pt: {path}")
        entry = matches[0]
        stamp = path.stat()
        fingerprint = hashlib.sha256(f"{path}|{stamp.st_size}|{stamp.st_mtime_ns}|{entry.CRC}".encode()).hexdigest()[:16]
        directory = SCRATCH / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{variant}_{fingerprint}.pt"
        if not target.is_file() or target.stat().st_size != entry.file_size:
            temporary = target.with_suffix(".part")
            with archive.open(entry) as source, temporary.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            temporary.replace(target)
    return target, entry.filename


def load_vietocr_checkpoint(variant, path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if "eval_setup" not in payload or payload.get("weight_kind") != "ema":
        raise ValueError(f"Chọn best_macro_cer.pt chứa trọng số EMA của {MODEL_NAMES[variant]}: {path}")
    settings = dict(payload["eval_setup"])
    experiment = settings.pop("experiment")
    model_args = settings.pop("model")
    if experiment != variant:
        raise ValueError(f"Chọn best_macro_cer.pt của {MODEL_NAMES[variant]}: {path}")
    if settings != EVAL_SETTINGS or payload["split_sha256"] != SPLIT_HASHES or payload["vocab"] != VOCAB:
        raise ValueError(f"Cách xử lý ảnh, giải mã, vocab hoặc SHA-256 của Stage 1 khác checkpoint: {path}")
    info = dict(path=str(path), epoch=payload["epoch"], step=payload["step"],
                epoch_fraction=payload.get("epoch_fraction", 1.), val_macro_cer=payload["selection_cer"],
                weight_kind="ema", decoding="greedy", test_decode_limit=MAX_DECODE_STEPS,
                verified_split_hashes=sorted(SPLIT_HASHES))
    model = VietOCRTransformer(len(VOCAB), PAD, BOS, EOS, **model_args)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model, info


def predict_autoregressive(variant, model, images, widths):
    tokens, no_eos = model.generate(images, widths, MAX_DECODE_STEPS)
    if isinstance(tokens, torch.Tensor):
        tokens, no_eos = tokens.tolist(), no_eos.tolist()
    return [greedy_text(ids) for ids in tokens], no_eos


def amp():
    return torch.autocast("cuda", dtype=EVAL_DTYPE) if DEVICE.type == "cuda" else nullcontext()


def predict_fp16_checked(variant, model, images, widths):
    # Inspect classifier logits before the decoder masks PAD/BOS with -inf.
    head_name = {"crnn": "fc", "hoang_transformer": "output"}.get(variant, "classifier")
    bad = torch.zeros((), dtype=torch.bool, device=images.device)

    def check_logits(_module, _inputs, logits):
        bad.logical_or_(~torch.isfinite(logits).all())

    with getattr(model, head_name).register_forward_hook(check_logits):
        with amp():
            predictions, no_eos = predict_batch(variant, model, images, widths)
        if not bad.item():
            return predictions, no_eos, False
        bad.zero_()
        predictions, no_eos = predict_batch(variant, model, images, widths)
        if bad.item():
            raise RuntimeError(f"Logits vẫn có NaN/Inf khi thử lại FP32 với {MODEL_NAMES[variant]}.")
    return predictions, no_eos, True


def predict_test_batch(variant, model, pixels, widths):
    images, widths = to_gpu(pixels, widths)
    if DEVICE.type == "cuda" and EVAL_DTYPE == torch.float16:
        return predict_fp16_checked(variant, model, images, widths)
    with amp():
        predictions, no_eos = predict_batch(variant, model, images, widths)
    return predictions, no_eos, False


def write_csv(path, fields, rows):
    temporary = path.with_suffix(".part")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, payload):
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def model_result_file(target, variant, filename):
    if ORGANIZE_BY_DATASET:
        return target / f"{variant}_{filename}"
    return target / variant / filename


@torch.inference_mode()
def score_test(variant, model, loader, domains, subsets, predictions_path):
    counts = {group: Counts() for group in ("all", *domains, *subsets)}
    partial = predictions_path.with_suffix(".part")
    retries = 0
    try:
        with partial.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("path", "domain", "reference", "prediction", "no_eos"))
            for pixels, widths, _, _, refs in tqdm(loader, desc="Greedy test", leave=False):
                check_budget()
                predictions, no_eos, retried = predict_test_batch(variant, model, pixels, widths)
                retries += retried
                for (path, ref, domain), prediction, missed in zip(refs, predictions, no_eos, strict=True):
                    counts["all"].add(ref, prediction, bool(missed))
                    counts[domain].add(ref, prediction, bool(missed))
                    for group, paths in subsets.items():
                        if path in paths:
                            counts[group].add(ref, prediction, bool(missed))
                    writer.writerow((path, domain, ref, prediction, None if missed is None else int(missed)))
        if counts["all"].n != len(loader.dataset) or any(counts[group].n != len(paths) for group, paths in subsets.items()):
            raise RuntimeError("Số dòng đã chấm khác manifest test.")
        report = {group: counter.report() for group, counter in counts.items()}
        if variant == "crnn":
            for metrics in report.values():
                metrics["no_eos"] = None
        report["macro"] = {key: sum(report[domain][key] for domain in domains) / len(domains)
                           for key in ("cer", "wer", "exact_match")}
        partial.replace(predictions_path)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return report, retries


def test_model(variant, model, loader, domains, subsets, target, info):
    predictions_path = model_result_file(target, variant, "test_predictions.csv")
    predictions_path.parent.mkdir(exist_ok=True)
    val_cer = info["val_macro_cer"]
    val_label = f"{val_cer:.3f}%" if val_cer is not None else "chưa ghi"
    print(f"\\nTest {MODEL_NAMES[variant]} | epoch {info['epoch']} | {info['weight_kind']} "
          f"| Macro-CER validation {val_label}", flush=True)
    archive_entry = f" → {info['archive_member']}" if info["archive_member"] else ""
    print(f"Checkpoint {info['path']}{archive_entry}", flush=True)
    report, retries = score_test(variant, model, loader, domains, subsets, predictions_path)
    write_json(model_result_file(target, variant, "test_metrics.json"), report)
    write_csv(model_result_file(target, variant, "test_metrics.csv"), ("split", "n", *METRIC_KEYS),
              (dict(split=split, **report[split]) for split in ("macro", "all", *domains, *subsets)))
    print(f"Đã chấm {report['all']['n']:,} dòng | Test Macro-CER {report['macro']['cer']:.3f}%", flush=True)
    if retries:
        print(f"Đã chạy lại {retries:,} batch bằng FP32.", flush=True)
    return report, retries


def show_comparison(title, reports, split_order, target):
    rows = []
    table = [
        "| Tập test | Model | Số dòng | CER ↓ | WER ↓ | Exact Match ↑ | Thiếu EOS |",
        "| :-- | :-- | --: | --: | --: | --: | --: |",
    ]
    for split in split_order:
        count_split = "all" if split == "macro" else split
        n = next(iter(reports.values()))[count_split]["n"]
        row = {"split": split, "n": n}
        for variant, title_variant in MODEL_NAMES.items():
            if reports[variant][count_split]["n"] != n:
                raise RuntimeError(f"Số dòng test khác nhau giữa các model ở {split}.")
            formatted = [split, title_variant, f"{n:,}"]
            for metric in METRIC_KEYS:
                value = reports[variant][split].get(metric)
                row[f"{variant}_{metric}"] = value
                formatted.append("–" if value is None else f"{value:,}" if metric == "no_eos" else f"{value:.2f}%")
            table.append("| " + " | ".join(formatted) + " |")
        rows.append(row)
    write_csv(target / "comparison_test.csv", tuple(rows[0]), rows)
    display(Markdown(f"### {title}\\n\\n" + "\\n".join(table)))
    print(f"Đã lưu bảng so sánh tại {target / 'comparison_test.csv'}", flush=True)


@torch.inference_mode()
def smoke_comparison(suites, models):
    for title, _, dataset, _, _ in suites:
        indices = sorted(range(len(dataset)), key=dataset.lengths.__getitem__, reverse=True)[:EVAL_BATCH]
        pixels, widths, _, _, _ = collate_lines([dataset[i] for i in indices])
        pixels = F.pad(pixels, (0, EVAL_MAX_WIDTH - pixels.shape[-1]), value=255)
        for variant, model in models.items():
            model.to(DEVICE, memory_format=torch.channels_last)
            if DEVICE.type == "cuda":
                torch.cuda.reset_peak_memory_stats(DEVICE)
            try:
                predictions, _, retried = predict_test_batch(variant, model, pixels, widths)
                if len(predictions) != len(indices):
                    raise RuntimeError(f"Số dự đoán khác số ảnh khi thử {MODEL_NAMES[variant]}.")
                peak = (f" | peak {torch.cuda.max_memory_allocated(DEVICE) / 2**30:.2f} GiB"
                        if DEVICE.type == "cuda" else "")
                print(f"Smoke OK | {title} | {MODEL_NAMES[variant]} | {len(indices)} dòng | "
                      f"width {pixels.shape[-1]} | FP32 retry {int(retried)}{peak}", flush=True)
            finally:
                model.cpu()


def run_comparison():
    stage1_target = OUTPUT / "stage1" if ORGANIZE_BY_DATASET else OUTPUT
    suites = [("Stage 1", stage1_target, LineDataset(TEST_ROWS, EVAL_MAX_WIDTH), DOMAINS, {"unseen": UNSEEN})]
    if RUN_EXTERNAL_TEST:
        dataset, subsets = prepare_external()
        suites.append(("External OCR 25k", OUTPUT / "external_25k", dataset, EXTERNAL_DOMAINS, subsets))
    paths = {variant: find_checkpoint(variant) for variant in MODEL_NAMES}
    models, provenance = {}, {}
    for variant, path in paths.items():
        weight_path, archive_member = unpack_checkpoint(path, variant)
        model, info = load_model(variant, weight_path)
        models[variant] = model.eval()
        provenance[variant] = dict(info, path=str(path), archive_member=archive_member,
                                   checkpoint_sha256=sha_file(weight_path),
                                   parameters=sum(p.numel() for p in model.parameters()))
    if SMOKE_ONLY:
        smoke_comparison(suites, models)
        return

    checkpoints_path = OUTPUT / "checkpoints.json"
    protocol_path = OUTPUT / "test_protocol.json"
    write_json(checkpoints_path, provenance)
    precision = "fp32" if DEVICE.type != "cuda" else "fp16" if EVAL_DTYPE == torch.float16 else "bf16"
    protocol = dict(device=torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else str(DEVICE),
                    precision=precision, eval_batch=EVAL_BATCH, fp32_retry_batches={},
                    evaluation=EVAL_SETTINGS, stage1_split_sha256=SPLIT_HASHES,
                    datasets={title: dict(n=len(dataset), domains=list(domains),
                                          subset_counts={name: len(paths) for name, paths in subsets.items()})
                              for title, _, dataset, domains, subsets in suites})
    write_json(protocol_path, protocol)

    for title, target, dataset, domains, subsets in suites:
        target.mkdir(exist_ok=True)
        loader, _ = make_loader(dataset, EVAL_BATCH, False, WORKERS)
        print(f"Chấm {title} | {len(dataset):,} dòng test.", flush=True)
        reports = {}
        protocol["fp32_retry_batches"][title] = {}
        for variant, model in models.items():
            model.to(DEVICE, memory_format=torch.channels_last)
            try:
                reports[variant], retries = test_model(variant, model, loader, domains, subsets, target, provenance[variant])
            except BudgetReached:
                print(f"Hết ngân sách thời gian khi test {title} với {MODEL_NAMES[variant]}. "
                      f"Các model đã chấm đủ trên tập này: {', '.join(reports) or 'chưa có'}.")
                return
            finally:
                model.cpu()
            protocol["fp32_retry_batches"][title][variant] = retries
            write_json(protocol_path, protocol)
        show_comparison(title, reports, ("macro", "all", *domains, *subsets), target)
        del loader
    print(f"Đã lưu toàn bộ kết quả tại {OUTPUT}", flush=True)

'''

INSPECT_EXTERNAL = '''# Đổi thành True và chạy lại riêng cell này để xem ảnh lỗi.
SHOW_EXTERNAL_ERRORS = False
INSPECT_MODEL = "position_attention"  # crnn, hoang_transformer, aux_ctc, position_attention
INSPECT_GROUP = "vi"  # vi, en, random, clean, real_degraded hoặc all
TOP_K = 5

if SHOW_EXTERNAL_ERRORS:
    predictions_path = model_result_file(OUTPUT / "external_25k", INSPECT_MODEL, "test_predictions.csv")
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Chạy xong phần test External trước: {predictions_path}")
    dataset, quality_groups = prepare_external()
    if INSPECT_GROUP not in ("all", *EXTERNAL_DOMAINS, *quality_groups):
        raise ValueError(f"Nhóm External không hợp lệ: {INSPECT_GROUP}")
    error_rows = []
    with predictions_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if INSPECT_GROUP in quality_groups:
                in_group = row["path"] in quality_groups[INSPECT_GROUP]
            else:
                in_group = INSPECT_GROUP in ("all", row["domain"])
            if in_group and row["reference"] != row["prediction"]:
                errors = edit_distance(row["prediction"], row["reference"])
                error_rows.append((errors / len(row["reference"]), errors, row))
    error_rows.sort(key=lambda item: item[0], reverse=True)
    if not error_rows:
        print(f"Không tìm thấy lỗi trong nhóm {INSPECT_GROUP}.")
    row_index = {path: index for index, (path, _, _) in enumerate(dataset.rows)}
    try:
        for rank, (cer, errors, row) in enumerate(error_rows[:TOP_K], start=1):
            pixels, *_ = dataset[row_index[row["path"]]]
            print(f"{rank}. {row['path']} | CER dòng {cer:.1%} | {errors} phép sửa")
            print("Nhãn gốc  ", row["reference"])
            print("Dự đoán   ", row["prediction"])
            preview = Image.fromarray(pixels)
            preview.thumbnail((1100, IMAGE_HEIGHT))
            display(preview)
    finally:
        if dataset.reader is not None:
            dataset.reader.close()
'''


def build(four_models=False, colab=False):
    four_models = four_models or colab
    output = COLAB_OUTPUT if colab else FOUR_OUTPUT if four_models else OUTPUT
    model_names = {**REFERENCE_NAMES, **VIETOCR_NAMES} if four_models else VIETOCR_NAMES
    layouts = {variant: (f"{variant}_best_macro_cer.pt", f"{VARIANTS[variant][2]}/best_macro_cer.pt")
               for variant in VIETOCR_NAMES}
    setup = SETUP.replace("__CHECKPOINTS__", pformat(dict.fromkeys(model_names), sort_dicts=False))
    if four_models:
        layouts.update(REFERENCE_LAYOUTS)
        setup = setup.replace("EVAL_BATCH = 96", 'EVAL_BATCH = 64')
        setup = setup.replace('"/kaggle/working/vietocr_b_test_comparison"', '"/kaggle/working/ocr_four_model_test"')
    output_dir = "ocr_four_model_test" if four_models else "vietocr_b_test_comparison"
    data_source = (SOURCE / "data.py").read_text(encoding="utf-8")
    if colab:
        setup = COLAB_SETUP
        data_source = data_source.replace("trong Kaggle Input", "từ Drive")
    results_location = ("**DATA của nhóm → OCR_eval_4_models → thư mục của lượt chạy**"
                        if colab else f"**Output → {output_dir}**")
    stage1_table = "stage1/comparison_test.csv" if colab else "comparison_test.csv"
    files_note = ("Mỗi thư mục tập test gom cả bốn model. Các tệp riêng có tên dạng "
                  "`<model>_test_metrics.csv`, `<model>_test_metrics.json` và `<model>_test_predictions.csv`."
                  if colab else "Mỗi thư mục model của từng tập chứa `test_metrics.csv`, `test_metrics.json` và `test_predictions.csv`.")
    training = (SOURCE / "training.py").read_text(encoding="utf-8")
    scoring = training[:training.index("\n\n@torch.inference_mode()")]
    # Model construction is specific to each checkpoint in this notebook.
    scoring = scoring[:scoring.index("\n\ndef make_model(")] + scoring[scoring.index("\n\ndef greedy_text("):]
    if colab:
        introduction = """# Test 4 model OCR trên Google Colab

Một lượt chạy chấm **CRNN**, **Model 2 của Hoàng**, **Auxiliary CTC** và **Position Attention**
trên **54.828 dòng Stage 1** và **25.000 dòng External**. Bốn checkpoint lần lượt dùng cùng
GPU, batch, tiền xử lý và nhãn. Notebook chấm CER, WER, Exact Match và số dòng thiếu EOS.

## Chuẩn bị My Drive

1. Dùng tài khoản Google chạy Colab để thêm lối tắt đến thư mục **DATA** của nhóm vào **My Drive**,
   đặt tên **OCR_DATA**. Nếu lối tắt `OCR_DATA` sẵn có mở ra thư mục cha chứa `DATA`, notebook
   cũng nhận cấu trúc đó. CRNN, Model 2 của Hoàng, split Stage 1 và hai ZIP được đọc từ thư mục này.
   [DATA của nhóm](https://drive.google.com/drive/folders/15phi71lVMWaNjh33PhPZkQazUabvTCUq)
2. Notebook đọc các checkpoint đã có sẵn trong **DATA**.

   | Model | Epoch best | Đường dẫn trong DATA |
   | --- | ---: | --- |
   | CRNN | 15 | `checkpoints_model1_crnn/crnn_best_macro_cer.pt` |
   | Model 2 của Hoàng | 14 | `checkpoints_model2_transformer/cnn_transformer_scratch_t4_v1/best_macro_cer.pt` |
   | Auxiliary CTC | 13 | `checkpoints_model3_moe_ctc/best_macro_cer.zip` |
   | Position Attention | 19 | `checkpoints_model4_moe_posstionattention/best_macro_cer.zip` |

   Colab đọc ZIP đã upload và tự lấy trọng số. Nếu thư mục có sẵn bản `.pt`, notebook ưu tiên tệp `.pt`.
3. Mở file `.ipynb` này trong Colab. Chọn **Runtime → Change runtime type** rồi chọn **T4 GPU**, **L4** hoặc **A100**.
   Chạy cell đầu để gắn Drive và kiểm tra đường dẫn, sau đó chọn **Run all**. Cell đầu hỗ trợ chỉnh
   `DATA_ROOT` hoặc từng đường dẫn `CHECKPOINTS` nếu bạn lưu tệp ở vị trí khác.

Cell đầu thử quyền ghi trong thư mục `DATA/OCR_eval_4_models` của nhóm. Chạy Colab bằng tài khoản có quyền
chỉnh sửa thư mục `DATA`. Mỗi lượt test tạo một thư mục có dấu thời gian trên Drive nhóm.
Khi chấm xong một model, notebook ghi ngay dự đoán và metric vào thư mục của tập tương ứng.
Khi chấm xong một tập, notebook ghi thêm bảng so sánh của tập đó.
[Mở DATA của nhóm](https://drive.google.com/drive/folders/15phi71lVMWaNjh33PhPZkQazUabvTCUq)

## Kiểm tra nhanh trên T4

T4 mặc định dùng **FP16, batch 16**. L4 và A100 có BF16 phần cứng, mặc định dùng batch 32 và 64
tương ứng. Notebook kiểm tra logits khi chạy FP16 và chấm lại đúng batch bằng FP32 nếu gặp NaN/Inf.
Số batch phải chấm lại được ghi vào `test_protocol.json`. [Thông số NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/)

Nếu muốn thử trước, đặt `SMOKE_ONLY = True` trong cell đầu và bấm **Run all**. Notebook thử mỗi model
trên một batch ảnh rộng đến 3.200 px ở mỗi tập và in `Smoke OK` cùng peak VRAM. Nếu hết VRAM,
đặt `EVAL_BATCH = 8` rồi thử lại. Khi đủ tám dòng `Smoke OK`, chuyển `SMOKE_ONLY = False` và bấm
**Run all** để chấm toàn bộ hai tập. Mọi model trong một lượt chấm dùng cùng batch.

## Cách chấm

CRNN dùng CTC greedy. Ba Transformer dùng greedy với chung giới hạn **342 bước**. Notebook gốc
của Hoàng đặt 256 bước. Cột thiếu EOS của CRNN để trống vì CTC kết thúc theo số frame ảnh.
Điểm validation trong `checkpoints.json` ghi nguồn checkpoint. Các bảng bên dưới dùng nhãn test.
`test_protocol.json` ghi GPU, độ chính xác số, batch, cấu hình ảnh và hash split của lượt chấm.
Notebook sao chép ZIP ảnh vào ổ tạm của phiên khi đủ chỗ để đọc ảnh nhanh hơn.
"""
    elif four_models:
        introduction = """# Test 4 model OCR trên Kaggle offline

Chấm **CRNN**, **Model 2 CNN–Transformer của Hoàng**, **Auxiliary CTC** và **Position Attention**
trên cả Stage 1 và External OCR 25k. Bốn model lần lượt dùng cùng GPU, batch, tiền xử lý và nhãn.

## Chuẩn bị input

1. Gắn Kaggle Dataset **OCR Stage 1** đã upload. Dataset này cần có ảnh và các split Stage 1.
2. Tạo Kaggle Dataset **External OCR Test 25k** từ ZIP trên Drive, rồi gắn qua **Add Input**.
   Notebook nhận ZIP hoặc thư mục giải nén có `ext_test_all.txt`. [External OCR Test 25k](https://drive.google.com/file/d/131Mf3tmaM37omqQWgUUaUucbNpcBHufR/view)
3. Tải hai checkpoint của nhóm về máy, giữ tên `crnn_best_macro_cer.pt` cho CRNN và đổi tên
   `best_macro_cer.pt` của Hoàng thành `hoang_best_macro_cer.pt`. Đưa hai tệp vào một Kaggle Dataset
   riêng, ví dụ **OCR Reference Checkpoints**, rồi gắn dataset đó vào notebook.
   [CRNN epoch 15](https://drive.google.com/file/d/1lWtQMXzQmCI7GNdFSZn6hNrFBnRLnuAZ/view) ·
   [Model 2 của Hoàng epoch 14](https://drive.google.com/file/d/1uyi89edGya6bCThU0U-cn9qBI7MMwyvO/view)
4. Gắn output của hai phiên Kaggle đã train **Auxiliary CTC** và **Position Attention** qua
   **Add Input → Notebook Output Files**. Mỗi output cần có `best_macro_cer.pt` trong thư mục
   run tương ứng. Position Attention của bạn chọn phiên có best ở epoch 19. Nếu muốn lưu bản
   sao lên Drive để chia sẻ, tải hai tệp `best_macro_cer.pt` từ tab **Output** về máy rồi upload
   vào hai thư mục riêng, hoặc đổi tên thành `aux_ctc_best_macro_cer.pt` và
   `position_attention_best_macro_cer.pt` trước khi upload.
5. Trong cell đầu, giữ `CHECKPOINTS` là `None` cho mỗi model nếu chỉ có một tệp phù hợp.
   Khi cần chọn thủ công, bấm **Copy path** trên tệp thật và điền đường dẫn vào đúng khóa.
   Chọn **RTX PRO 6000**, **Internet Off**, rồi bấm **Save Version → Save & Run All**.

## Đọc kết quả

CRNN dùng CTC greedy. Ba Transformer dùng decoder greedy với cùng giới hạn **342 bước**.
Notebook gốc của Hoàng đặt giới hạn 256 bước. Dữ liệu và cách tính điểm dùng chung trong lượt chấm mới.
Cột thiếu EOS của CRNN để trống vì CTC kết thúc theo số frame ảnh.
Điểm validation đi kèm checkpoint chỉ dùng để xác định phiên huấn luyện.
`checkpoints.json` ghi epoch, loại trọng số và các hash split xác minh được.
Checkpoint CRNN gốc lưu vocab và cấu hình ảnh. Checkpoint của Hoàng lưu hash train, validation và vocab.
"""
    else:
        introduction = """# Pipeline B · Test Auxiliary CTC và Position Attention

Chấm cả hai checkpoint tốt nhất trong một phiên Kaggle offline. Hai model lần lượt dùng cùng GPU,
cùng ảnh test, cách tiền xử lý, thứ tự batch, BF16 và greedy decoding. Auxiliary CTC dùng decoder
để sinh chữ. Điểm validation chỉ ghi kèm checkpoint để đối chiếu phiên huấn luyện.

1. Tạo Kaggle Dataset cho `external_ocr_test_25k.zip`, ví dụ **External OCR Test 25k**.
   Upload ZIP nguyên gói chứa ảnh và các manifest `ext_test_*.txt`.
2. Import notebook này lên Kaggle. Chọn **RTX PRO 6000** và **Internet Off**. Qua **Add Input**,
   gắn **OCR Stage 1**, **External OCR Test 25k** và hai **Notebook Output Files** chứa
   `best_macro_cer.pt` của từng model. Với Position Attention, chọn output có best checkpoint
   epoch 19 nếu dùng kết quả bạn vừa train.
3. Giữ `RUN_EXTERNAL_TEST = True`. Notebook tự tìm dữ liệu External ở dạng ZIP hoặc thư mục
   đã giải nén. Khi cần điền thủ công, dán **Copy path** của ZIP hoặc thư mục chứa `ext_test_all.txt`
   vào `EXTERNAL_SOURCE`. Dán **Copy path** của từng `best_macro_cer.pt` vào `CHECKPOINTS` nếu cần.
4. Bấm **Save Version → Save & Run All**.
"""
    data_notes = """## Dữ liệu test

| Bộ test | Tập toàn bộ | Các nhóm trong bảng |
| --- | --- | --- |
| Stage 1 | `test_all_printed.txt` · 54.828 dòng | `vi`, `en`, `meta`, `random` và `unseen` (32.624 dòng) |
| External | `ext_test_all.txt` · 25.000 dòng | `vi` (10.000), `en` (10.000), `random` (5.000), `clean` (7.383) và `real_degraded` (17.617) |

Stage 1 dùng SHA-256 của split và vocab để kiểm tra checkpoint. `unseen` là tập con của `all`.
External đối chiếu nhãn và đường dẫn của sáu TSV trong ZIP. Ba miền và hai nhóm chất lượng ảnh
là hai cách chia cùng 25.000 dòng.

Mỗi ảnh được đưa về một kênh xám, cao 64 px và rộng tối đa 3.200 px. Mỗi batch đệm trắng ở bên phải
đến bội số của 4 rồi chuẩn hóa về khoảng −1 đến 1. Độ rộng thật được giữ để tính số frame CTC và mask
vùng đệm ảnh của Transformer. Bốn model dùng cùng thứ tự và cách ghép batch khi chấm.
"""
    if colab:
        data_notes += """
Phần External dùng cùng sáu manifest và công thức CER, WER, Exact Match trong notebook của nhóm.
Notebook này chạy suy luận một lần trên `all`, rồi dùng lại dự đoán để tính điểm theo miền và chất lượng.
Trong notebook tham chiếu, mỗi TSV chạy riêng. Cách đệm ảnh theo batch có thể làm số điểm lệch nhẹ.
[Data_test_ngoài.ipynb](https://drive.google.com/file/d/1oJ5WcXLf7bj9pqVNlP6MU4si-IgrIfVX/view?usp=sharing)
"""
    cells = [
        nbf.v4.new_markdown_cell(introduction + f"""
Hai bảng nằm trong {results_location}.

| Tập test | Bảng kết quả |
| --- | --- |
| Stage 1 | `{stage1_table}` |
| External OCR 25k | `external_25k/comparison_test.csv` |

{files_note}
Tệp `checkpoints.json` ghi nguồn trọng số và Macro-CER validation.
"""),
        nbf.v4.new_code_cell(setup.strip()),
        nbf.v4.new_markdown_cell(data_notes),
        nbf.v4.new_code_cell(data_source),
        nbf.v4.new_code_cell(EXTERNAL.strip()),
        nbf.v4.new_markdown_cell("""## Model và cách tính điểm

Checkpoint cung cấp cấu hình kiến trúc của từng bản. Các Transformer dùng greedy với KV cache.

| Chỉ số | Cách tính trên một nhóm |
| --- | --- |
| CER ↓ | Tổng số thao tác chèn, xóa, thay ký tự chia cho tổng số ký tự trong nhãn |
| WER ↓ | Tổng số thao tác chèn, xóa, thay từ chia cho tổng số từ trong nhãn. Tách từ bằng khoảng trắng |
| Exact Match ↑ | Số dòng dự đoán khớp nguyên văn với nhãn chia cho tổng số dòng |
| Thiếu EOS ↓ | Số dòng mà decoder chưa sinh ký hiệu kết thúc trong 342 bước |

`macro` lấy trung bình CER, WER và Exact Match của các miền, với trọng số bằng nhau.
Stage 1 có bốn miền và External có ba miền. `clean`, `real_degraded` và `unseen` có hàng điểm riêng.
`all` tính trên toàn bộ corpus test. Cột thiếu EOS hiển thị số đếm ở từng tập; xem dòng `all`
để biết tổng số dòng thiếu EOS.
"""),
        nbf.v4.new_code_cell(inline_source("src/models/transformer/vietocr.py")),
    ]
    if four_models:
        cells.extend(nbf.v4.new_code_cell(inline_source(path)) for path in (
            "src/models/crnn/model.py", "src/models/transformer/hoang.py"))
        cells.append(nbf.v4.new_code_cell((SOURCE / "reference_checkpoints.py").read_text(encoding="utf-8")))
    loader, predictor = (("load_reference_or_vietocr", "predict_reference_or_vietocr") if four_models else
                         ("load_vietocr_checkpoint", "predict_autoregressive"))
    runner = (f"MODEL_NAMES = {pformat(model_names, sort_dicts=False)}\n"
              f"CHECKPOINT_LAYOUTS = {pformat(layouts, sort_dicts=False)}\n\n{EVALUATE.strip()}\n\n"
              f"load_model = {loader}\npredict_batch = {predictor}\nrun_comparison()")
    cells.extend([nbf.v4.new_code_cell(scoring), nbf.v4.new_markdown_cell("## Chạy test và xuất bảng so sánh"),
                  nbf.v4.new_code_cell(runner)])
    if colab:
        cells.extend([
            nbf.v4.new_markdown_cell("""## Xem các dòng OCR lỗi trên External

Cell này đọc tệp `<model>_test_predictions.csv` sau khi test để xem ảnh, nhãn và dự đoán cạnh nhau.
Bật `SHOW_EXTERNAL_ERRORS`, chọn model và nhóm, rồi chạy riêng cell. Các ảnh được xếp theo CER từng dòng.
"""),
            nbf.v4.new_code_cell(INSPECT_EXTERNAL.strip()),
        ])
    metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "accelerator": "GPU",
    }
    if colab:
        metadata["colab"] = {"name": output.name}
    notebook = nbf.v4.new_notebook(cells=cells, metadata=metadata)
    for index, cell in enumerate(cells):
        if cell.cell_type == "code":
            compile(cell.source, f"{output.name}:cell{index}", "exec")
    nbf.validate(notebook)
    nbf.write(notebook, output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--four-models", action="store_true")
    parser.add_argument("--colab", action="store_true")
    args = parser.parse_args()
    build(four_models=args.four_models, colab=args.colab)
