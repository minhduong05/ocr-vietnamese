# Backend OCR tiếng Việt (FastAPI)

Backend chạy bằng FastAPI/Uvicorn, sử dụng detector **PP-OCRv6 Medium** (Transformers/PyTorch + OpenCV nắn phối cảnh 4 góc trong `src/pipeline/detector.py`) để phát hiện vùng/dòng chữ, sau đó nhận dạng từng dòng bằng checkpoint của nhóm. Web demo trong `apps/web` gọi backend này qua HTTP; có thể chạy OCR bằng dòng lệnh qua `apps/api/ocr_cli.py`.

| Model (`model`) | Chữ in (`printed`) | Chữ viết tay (`handwritten`) |
| --- | --- | --- |
| `crnn` | Phase 1 gốc, epoch 15 (CER External 6,38%) | Phase 2 full fine-tune, epoch 76 |
| `transformer` | Phase 1 gốc, epoch 14 (CER External 8,74%) | Phase 2 full fine-tune, epoch 45 |
| `moe_aux_ctc` | Phase 1, CER External 9,59% | Chưa train |
| `moe_position_attention` | Phase 1, CER External 10,53% | Chưa train |

Tiền xử lý và giải mã giống lúc chấm test: ảnh xám cao 64 px, rộng tối đa 3.200 px, đệm trắng đến bội số 4, chuẩn hóa 0,5/0,5. CRNN giải mã CTC greedy; ba Transformer giải mã greedy tối đa 342 bước. Độ tin cậy của một dòng là trung bình xác suất của các ký tự model chọn.

## Khởi động

Cần Python 3.11 trở lên. Chạy tại thư mục gốc repo:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Máy không có GPU NVIDIA:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# Hoặc máy có GPU NVIDIA (driver CUDA 12.6 trở lên):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

python -m pip install -r apps/api/requirements.txt gdown
python scripts/fetch_api_checkpoints.py
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

Nếu PowerShell chặn `Activate.ps1`, chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` một lần.
Có thể chạy từ thư mục `apps/api` bằng `uvicorn main:app --port 8000`. Nhật ký nằm trong `apps/api/logs/api.log` và `apps/api/logs/crash.log`.

## Tải checkpoint từ Drive của nhóm

Checkpoint không nằm trong Git. Script `scripts/fetch_api_checkpoints.py` tự tải bốn checkpoint chính (`crnn` và `transformer` cho `printed`/`handwritten`) và kiểm tra SHA-256. Nếu thư mục Drive đã đồng bộ về máy, dùng `--drive-root "D:/Hoc_sau_project"`.

| ID | Tệp trên Drive | Đường dẫn mặc định (`fetch_api_checkpoints.py`) | Đường dẫn rút gọn được hỗ trợ | Biến ghi đè |
| --- | --- | --- | --- | --- |
| `crnn_printed` | [CRNN gốc](https://drive.google.com/file/d/1lWtQMXzQmCI7GNdFSZn6hNrFBnRLnuAZ/view) | `checkpoints/crnn/printed/crnn_best_macro_cer.pt` | `checkpoints/printed/crnn.pt` | `OCR_CRNN_PRINTED_CHECKPOINT` |
| `transformer_printed` | [Transformer OCR gốc](https://drive.google.com/file/d/1uyi89edGya6bCThU0U-cn9qBI7MMwyvO/view) | `checkpoints/transformer_ocr/printed/best_macro_cer.pt` | `checkpoints/printed/transformer.pt` | `OCR_TRANSFORMER_PRINTED_CHECKPOINT` |
| `crnn_handwritten` | [CRNN Full](https://drive.google.com/file/d/13aB0imyJE_NyO6oJRotB3JBrKquBxSfB/view) | `checkpoints/crnn/handwritten/best_merged.pt` | `checkpoints/handwritten/crnn.pt` | `OCR_CRNN_HANDWRITTEN_CHECKPOINT` |
| `transformer_handwritten` | [Transformer OCR Full](https://drive.google.com/file/d/1CGcYfCh-g0vPNjcC0f9yc4hfl6eCW-jh/view) | `checkpoints/transformer_ocr/handwritten/best_macro_cer.pt` | `checkpoints/handwritten/transformer.pt` | `OCR_TRANSFORMER_HANDWRITTEN_CHECKPOINT` |

Để dùng thêm hai bản MoE Phase 1 (`printed`), tải từ [thư mục dự án trên Drive](https://drive.google.com/drive/folders/1niiF0KBVzZC7qm3MAbUub7TtWCz9HUr0?usp=sharing):

- `DATA/checkpoints_model3_moe_ctc/best_macro_cer.zip` → `checkpoints/printed/moe_aux_ctc.zip` (giữ nguyên ZIP)
- `DATA/checkpoints_model4_moe_posstionattention/best_macro_cer.zip` → `checkpoints/printed/moe_position_attention.zip`

Không cần đủ cả sáu tệp: model nào thiếu tệp sẽ bị khóa trên web. Backend tự nhận dạng loại checkpoint và báo lỗi nếu đặt nhầm.

## Chạy OCR bằng dòng lệnh

```powershell
python apps/api/ocr_cli.py --list
python apps/api/ocr_cli.py apps/web/public/samples/truyen-kieu.png
python apps/api/ocr_cli.py anh_viet_tay.jpg --model transformer --mode handwritten
python apps/api/ocr_cli.py anh.png --json > ket_qua.json
```

## Biến môi trường

| Biến môi trường | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `OCR_CHECKPOINT_DIR` | `<repo>/checkpoints` | Thư mục chứa checkpoint |
| `OCR_DEVICE` | `auto` | `cpu`, `cuda`, `cuda:0` hoặc `auto` (dùng GPU nếu có, tự chuyển CPU nếu CUDA lỗi) |
| `OCR_DETECTOR` | `paddle` | `paddle` (PP-OCRv6 Medium mặc định), `projection` (chiếu ngang Otsu), hoặc `auto` (ưu tiên PP-OCRv6, fallback `projection`) |
| `OCR_DETECTOR_CHECKPOINT` | *(trống)* | Thư mục cục bộ chứa `config.json`, `preprocessor_config.json`, `model.safetensors` của [PP-OCRv6](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors) để chạy offline |
| `OCR_MAX_LOADED_MODELS` | `3` | Số model giữ trong bộ nhớ cùng lúc |
| `OCR_CORS_ORIGINS` / `OCR_WEB_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Danh sách origin được phép gọi API (phân cách dấu phẩy) |

## Gọi từ frontend

| Endpoint | Mô tả |
| --- | --- |
| `GET /health` · `GET /api/v1/health` | Trạng thái, thiết bị, detector và checkpoint hiện có trên đĩa |
| `GET /api/v1/models` | Danh sách model và trạng thái dùng được cho từng kiểu chữ (`printed` / `handwritten`) |
| `POST /api/v1/ocr` | `multipart/form-data`: `image` (JPG/PNG/WebP/BMP, ≤ 15 MB, ≤ 20 triệu pixel), `mode`, `model` |
| `GET /docs` · `GET /openapi.json` | Swagger UI và OpenAPI schema |

Trọng số detector và recognizer được nạp lười (lazy load) khi có yêu cầu đầu tiên và giữ trong bộ nhớ. Dùng một worker nếu chia sẻ một GPU.

Đặt `NEXT_PUBLIC_OCR_API_URL=http://localhost:8000` trong `apps/web/.env.local` (hoặc địa chỉ máy backend nếu chạy qua LAN, đồng thời cấu hình `OCR_CORS_ORIGINS` / `OCR_WEB_ORIGINS`).

```bash
curl -F "image=@apps/web/public/samples/thong-bao.jpg" -F "mode=printed" -F "model=crnn" http://127.0.0.1:8000/api/v1/ocr
```

Ví dụ JSON trả về:

```json
{
  "image": { "width": 800, "height": 600 },
  "lines": [
    {
      "id": "line-1",
      "polygon": [[24, 82], [354, 82], [354, 124], [24, 124]],
      "text": "Xin chào Việt Nam",
      "confidence": 0.95,
      "finished": true,
      "no_eos": false
    }
  ],
  "text": "Xin chào Việt Nam",
  "timing": { "detection_ms": 10, "recognition_ms": 84, "total_ms": 94 },
  "model": { "id": "crnn_printed", "name": "crnn", "mode": "printed", "version": "original-epoch-15" },
  "device": "cuda",
  "detector": "paddle"
}
```

- `polygon` gồm bốn góc theo chiều kim đồng hồ từ góc trên trái, theo pixel của ảnh sau khi áp dụng EXIF.
- `text` là các dòng ghép bằng dấu xuống dòng. Ảnh trống trả `lines: []` và `text: ""`.
- `finished: false` / `no_eos: true` khi Transformer chạm giới hạn 342 bước mà chưa sinh EOS.
- Lỗi trả `{"detail": "..."}`: `400` khi ảnh/tham số không hợp lệ, `409` khi model chưa có checkpoint, `413` khi ảnh quá lớn, `503` khi không nạp được detector PP-OCRv6.

[Notebook demo Colab](../../notebooks/demo/Test%20OCR%20Phase%202%20on%20Your%20Images%20-%20Colab.ipynb)
