# Backend OCR (FastAPI)

Nhận ảnh đoạn văn, tách thành từng dòng, rồi nhận dạng mỗi dòng bằng checkpoint của nhóm.
Web demo trong `apps/web` gọi backend này. Có thể chạy OCR bằng dòng lệnh mà không cần web.

| Model (`--model`) | Chữ in (`printed`) | Chữ viết tay (`handwritten`) |
| --- | --- | --- |
| `crnn` | Phase 1, CER External 6,38% | Phase 2 full fine-tune |
| `transformer` | Phase 1, CER External 8,74% | Phase 2 full fine-tune |
| `moe_aux_ctc` | Phase 1, CER External 9,59% | Chưa train |
| `moe_position_attention` | Phase 1, CER External 10,53% | Chưa train |

Tiền xử lý và giải mã giống lúc chấm test: ảnh xám cao 64 px, rộng tối đa 3.200 px, đệm trắng
đến bội số 4, chuẩn hóa 0,5/0,5. CRNN giải mã CTC greedy, ba Transformer giải mã greedy tối đa 342 bước.
Độ tin cậy của một dòng là trung bình xác suất của các ký tự model chọn.

## 1. Cài môi trường Python

Cần Python 3.10 trở lên. Chạy các lệnh sau trong PowerShell, tại thư mục gốc của repo.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Máy không có GPU NVIDIA:
pip install torch --index-url https://download.pytorch.org/whl/cpu
# Hoặc máy có GPU NVIDIA (driver CUDA 12.6 trở lên):
# pip install torch --index-url https://download.pytorch.org/whl/cu126

pip install -r apps/api/requirements.txt
```

Nếu PowerShell chặn `Activate.ps1`, chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` một lần.

## 2. Tải checkpoint từ Drive của nhóm

Checkpoint không nằm trong Git. Tải từ [thư mục dự án trên Drive](https://drive.google.com/drive/folders/1niiF0KBVzZC7qm3MAbUub7TtWCz9HUr0?usp=sharing)
(đường dẫn dưới đây tính từ `Hoc_sau_project/`), rồi **đổi tên** và đặt vào thư mục `checkpoints/` ở gốc repo:

| Tệp trên Drive | Lưu thành |
| --- | --- |
| `DATA/checkpoints_model1_crnn/crnn_best_macro_cer.pt` | `checkpoints/printed/crnn.pt` |
| `DATA/checkpoints_model2_transformer/cnn_transformer_scratch_t4_v1/best_macro_cer.pt` | `checkpoints/printed/transformer.pt` |
| `DATA/checkpoints_model3_moe_ctc/best_macro_cer.zip` | `checkpoints/printed/moe_aux_ctc.zip` (giữ nguyên ZIP) |
| `DATA/checkpoints_model4_moe_posstionattention/best_macro_cer.zip` | `checkpoints/printed/moe_position_attention.zip` |
| `crnn_handwriting_runs/full/<mã lượt chạy>/best_merged.pt` | `checkpoints/handwritten/crnn.pt` |
| `transformer_ocr_handwriting_runs/full/<mã lượt chạy>/best_macro_cer.pt` | `checkpoints/handwritten/transformer.pt` |

Không cần đủ cả sáu tệp: model nào thiếu tệp sẽ bị khóa trên web. Nên có ít nhất `printed/crnn.pt`.
Với chữ viết tay, chọn lượt chạy có `result.json` / `results.json` tốt nhất. Thư mục `checkpoints/`
và mọi tệp `.pt`, `.zip` đã nằm trong `.gitignore`. Backend tự nhận dạng loại checkpoint và báo lỗi
nếu đặt nhầm, ví dụ để tệp Transformer vào chỗ của CRNN.

## 3. Chạy OCR bằng dòng lệnh

```powershell
cd apps/api
python ocr_cli.py --list                                   # xem checkpoint đã có / còn thiếu
python ocr_cli.py ..\web\public\samples\truyen-kieu.png     # CRNN, chữ in
python ocr_cli.py anh_viet_tay.jpg --model transformer --mode handwritten
python ocr_cli.py anh.png --json > ket_qua.json            # toàn bộ kết quả, kèm toạ độ dòng
```

Mỗi dòng in ra kèm độ tin cậy, ví dụ `  2. [97%] Trăm năm trong cõi người ta,`.

## 4. Chạy máy chủ cho web

```powershell
cd apps/api
uvicorn main:app --port 8000
```

Mở <http://localhost:8000/docs> để thử API trên trình duyệt. Sau đó chạy web theo [apps/web/README.md](../web/README.md).
Lần đầu dùng một model, backend mất vài giây để nạp checkpoint. Các lần sau dùng bản đã nạp.

| Biến môi trường | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `OCR_CHECKPOINT_DIR` | `<repo>/checkpoints` | Thư mục chứa `printed/` và `handwritten/` |
| `OCR_DEVICE` | `auto` | `cpu`, `cuda` hoặc `auto` (dùng GPU nếu có) |
| `OCR_MAX_LOADED_MODELS` | `3` | Số model giữ trong bộ nhớ cùng lúc |
| `OCR_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Địa chỉ web được phép gọi API |

## API

| Phương thức | Đường dẫn | Mô tả |
| --- | --- | --- |
| GET | `/api/v1/health` | Trạng thái, thiết bị, thư mục checkpoint |
| GET | `/api/v1/models` | Model nào dùng được cho từng kiểu chữ, kèm lý do nếu thiếu |
| POST | `/api/v1/ocr` | `multipart/form-data`: `image`, `mode` (`printed`/`handwritten`), `model` |

`/api/v1/ocr` trả về `image`, `lines` (mỗi dòng có `polygon`, `text`, `confidence`, `finished`), `timing`,
`model`, `device`, đúng kiểu `OcrResponse` trong `apps/web/lib/types.ts`. Lỗi trả về `{"detail": "..."}`:
400 khi ảnh không đọc được, 409 khi model chưa có checkpoint, 413 khi ảnh quá 15 MB.

## Giới hạn

- Tách dòng (`ocr_service/detector.py`) dùng ngưỡng Otsu và chiếu ngang, không phải model học sâu.
  Phù hợp với ảnh văn bản thẳng, một cột, nền đồng đều. Ảnh nghiêng, nhiều cột hoặc chụp ngoài trời
  nên thay bằng detector như DBNet/PP-OCR, theo đề xuất ban đầu.
- Các model được train trên ảnh **một dòng**. Ảnh đã cắt sẵn một dòng cho kết quả sát nhất với bảng điểm.
- Ba model Transformer nhận dạng từng dòng một, để kết quả không đổi theo các dòng khác trong ảnh.
  Trên CPU, mỗi dòng mất khoảng vài trăm mili giây đến vài giây.
