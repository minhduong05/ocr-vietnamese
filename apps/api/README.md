# API OCR tiếng Việt

Backend chạy bằng FastAPI/Uvicorn và gọi pipeline Python trong `src/pipeline/`. Detector mặc định là PP-OCRv6 Medium chạy qua Transformers/PyTorch. OpenCV nắn vùng chữ, sau đó CRNN hoặc Transformer OCR nhận dạng từng vùng. Mọi frontend dùng cùng API HTTP.

## Khởi động

Chạy từ thư mục gốc repo với Python 3.11 trở lên.

```bash
python -m pip install -r apps/api/requirements.txt gdown
python scripts/fetch_api_checkpoints.py
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

Script so SHA-256 trước khi cài trọng số. Nếu Drive yêu cầu đăng nhập hoặc hết quota, có thể tải từng tệp bằng link dưới đây rồi lưu vào đúng đường dẫn. Nếu thư mục Drive đã đồng bộ, dùng `python scripts/fetch_api_checkpoints.py --drive-root "D:/Hoc_sau_project"`.

| ID | Tệp trên Drive | Đường dẫn cục bộ mặc định | Biến ghi đè |
| --- | --- | --- | --- |
| `crnn_printed` | [CRNN gốc](https://drive.google.com/file/d/1lWtQMXzQmCI7GNdFSZn6hNrFBnRLnuAZ/view) | `checkpoints/crnn/printed/crnn_best_macro_cer.pt` | `OCR_CRNN_PRINTED_CHECKPOINT` |
| `transformer_printed` | [Transformer OCR gốc](https://drive.google.com/file/d/1uyi89edGya6bCThU0U-cn9qBI7MMwyvO/view) | `checkpoints/transformer_ocr/printed/best_macro_cer.pt` | `OCR_TRANSFORMER_PRINTED_CHECKPOINT` |
| `crnn_handwritten` | [CRNN Full](https://drive.google.com/file/d/13aB0imyJE_NyO6oJRotB3JBrKquBxSfB/view) | `checkpoints/crnn/handwritten/best_merged.pt` | `OCR_CRNN_HANDWRITTEN_CHECKPOINT` |
| `transformer_handwritten` | [Transformer OCR Full](https://drive.google.com/file/d/1CGcYfCh-g0vPNjcC0f9yc4hfl6eCW-jh/view) | `checkpoints/transformer_ocr/handwritten/best_macro_cer.pt` | `OCR_TRANSFORMER_HANDWRITTEN_CHECKPOINT` |

API tự chọn CUDA khi PyTorch nhận GPU, hoặc dùng CPU. Đặt `OCR_DEVICE=cpu` hoặc `OCR_DEVICE=cuda:0` để chọn thiết bị. Detector mặc định là PP-OCRv6 Medium và tải trọng số public từ Hugging Face khi gọi lần đầu. Có thể đặt `OCR_DETECTOR_CHECKPOINT` trỏ tới thư mục có `config.json`, `preprocessor_config.json` và `model.safetensors` để chạy offline. `OCR_DETECTOR=projection` dùng phép chiếu ngang để thử luồng API trên ảnh một cột. [Checkpoint detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors)

## Gọi từ frontend

| Endpoint | Dùng cho |
| --- | --- |
| `GET /health` | Kiểm tra API phản hồi và checkpoint nào có trên đĩa |
| `GET /api/v1/models` | Trả một mảng JSON chứa bốn lựa chọn checkpoint |
| `POST /api/v1/ocr` | OCR ảnh trang |
| `GET /docs` · `GET /openapi.json` | Swagger UI và schema |

`available` kiểm tra sự tồn tại của tệp trên đĩa. Trọng số được nạp và giữ trong tiến trình khi có yêu cầu đầu tiên cho từng lựa chọn. Dùng một worker nếu chia sẻ một GPU.

Đặt `NEXT_PUBLIC_OCR_API_URL=http://localhost:8000` trong `apps/web/.env.local` hoặc biến môi trường của frontend. Nếu hai dịch vụ chạy trên hai máy cùng LAN, khởi động Uvicorn với `--host 0.0.0.0` rồi dùng địa chỉ máy backend làm base URL. CORS mặc định cho `http://localhost:3000` và `http://127.0.0.1:3000`. Với một origin khác, khai báo `OCR_WEB_ORIGINS` trên tiến trình API bằng danh sách origin phân cách dấu phẩy.

`GET /api/v1/models` trả trực tiếp `ModelOption[]`. Dùng `id` làm giá trị của lựa chọn trên UI, hiển thị `label`, lọc theo `mode` nếu UI có bộ chọn loại chữ và vô hiệu hóa mục có `available: false`.

| `id` trên giao diện | Giá trị form `mode` | Giá trị form `model` |
| --- | --- | --- |
| `crnn_printed` | `printed` | `crnn` |
| `transformer_printed` | `printed` | `transformer` |
| `crnn_handwritten` | `handwritten` | `crnn` |
| `transformer_handwritten` | `handwritten` | `transformer` |

Gửi `POST /api/v1/ocr` dạng `multipart/form-data` với ba trường bắt buộc `image`, `mode` và `model`. `image` nhận JPEG, PNG, WebP hoặc BMP, tối đa 10 MiB và 20 triệu pixel. Lấy `mode` và `name` từ mục đã chọn để điền lần lượt vào `mode` và `model`.

```bash
curl -F "image=@apps/web/public/samples/thong-bao.jpg" -F "mode=printed" -F "model=crnn" http://127.0.0.1:8000/api/v1/ocr
```

```ts
type ModelOption = {
  id: string
  name: "crnn" | "transformer"
  mode: "printed" | "handwritten"
  label: string
  available: boolean
}

async function listModels(baseUrl: string): Promise<ModelOption[]> {
  const response = await fetch(`${baseUrl}/api/v1/models`, { cache: "no-store" })
  if (!response.ok) throw new Error(`Không tải được danh sách model (HTTP ${response.status}).`)
  return response.json()
}

async function recognize(baseUrl: string, file: File, selection: ModelOption) {
  if (!selection.available) throw new Error(`Chưa có checkpoint cho ${selection.label}.`)
  const form = new FormData()
  form.append("image", file)
  form.append("mode", selection.mode)
  form.append("model", selection.name)
  const response = await fetch(`${baseUrl}/api/v1/ocr`, { method: "POST", body: form })
  const result = await response.json()
  if (!response.ok) {
    throw new Error(typeof result.detail === "string" ? result.detail : `OCR lỗi HTTP ${response.status}.`)
  }
  return result
}
```

Trình duyệt tự đặt `Content-Type` và boundary cho `FormData`. Hiển thị trạng thái đang nhận dạng trong lúc chờ phản hồi. API trả thời gian từng bước trong `timing` sau khi hoàn tất.

Ví dụ JSON trả về.

```json
{
  "image": { "width": 800, "height": 600 },
  "lines": [
    {
      "id": "line-1",
      "polygon": [[24, 82], [354, 82], [354, 124], [24, 124]],
      "text": "Xin chào Việt Nam",
      "confidence": 0.95,
      "no_eos": false
    }
  ],
  "text": "Xin chào Việt Nam",
  "timing": { "detection_ms": 10, "recognition_ms": 84, "total_ms": 94 },
  "model": { "id": "crnn_printed", "name": "crnn", "mode": "printed", "version": "original-epoch-15" }
}
```

- `polygon` gồm bốn góc theo chiều kim đồng hồ từ góc trên trái, theo pixel của ảnh sau khi áp dụng EXIF. Các vùng theo thứ tự đọc ưu tiên một cột. Một dòng viết tay có thể tách thành nhiều vùng.
- `text` là các vùng ghép bằng dấu xuống dòng. Ảnh trống trả `lines: []` và văn bản rỗng.
- `confidence` là điểm trung bình của các ký tự giữ lại trong khoảng 0–1. Transformer OCR dừng greedy khi gặp EOS hoặc sau 342 bước. Chạm giới hạn mà thiếu EOS trả `no_eos: true`.
- Lỗi trả JSON có `detail`. Mã `413` cho ảnh quá lớn, `422` cho input sai, `503` khi thiếu hoặc không nạp được checkpoint/detector.

[Notebook demo Colab](../../notebooks/demo/Test%20OCR%20Phase%202%20on%20Your%20Images%20-%20Colab.ipynb)
