# Web demo: nhận dạng đoạn văn tiếng Việt

Frontend Next.js (React + TypeScript) cho phần 3 của đề xuất: người dùng tải ảnh đoạn văn,
xem khung từng dòng trên ảnh, sửa văn bản nhận dạng, rồi sao chép hoặc tải TXT/JSON.

Web gọi backend OCR thật trong `apps/api` (mặc định `http://localhost:8000`). Backend tách dòng
(PP-OCRv6 Medium hoặc chiếu ngang Otsu) và nhận dạng bằng checkpoint của nhóm. Cách cài backend
và tải checkpoint: [apps/api/README.md](../api/README.md).

## Chạy

Cần Node.js 20.9 trở lên. Mở hai cửa sổ terminal:

```powershell
# Terminal 1: backend (từ thư mục gốc repo, sau khi đã cài Python và checkpoint theo apps/api/README.md)
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: web
cd apps/web
npm install
npm run dev        # mở http://localhost:3000
```

Góc trên bên phải hiện “Model thật, chạy trên CPU” (hoặc CUDA) khi đã nối được backend.
Model nào chưa có checkpoint sẽ bị khóa trong ô Mô hình, kèm tên tệp cần tải.

Muốn xem giao diện mà không cần backend, tạo `apps/web/.env.local` với dòng `NEXT_PUBLIC_OCR_API_URL=mock`
rồi chạy lại `npm run dev`. Ở chế độ này khung dòng được tìm trên trình duyệt (`lib/lineDetect.ts`), văn bản là
văn bản đúng của ảnh mẫu hoặc chữ giữ chỗ.

Bản build: `npm run build && npm start`. Kiểm tra kiểu: `npm run typecheck`.

## Tính năng

- Tải ảnh bằng nút chọn tệp, kéo thả vào khung, hoặc dán bằng Ctrl+V. Có 2 ảnh mẫu trong `public/samples/`.
- Chọn kiểu chữ (chữ in / chữ viết tay) và mô hình (CRNN, CNN + Transformer, hai bản Transformer + MoE). Danh sách lấy từ `GET /api/v1/models`.
- Ảnh hiện khung từng dòng, đánh số theo thứ tự đọc. Rê chuột hoặc bấm vào khung sẽ làm nổi dòng tương ứng ở danh sách, và ngược lại.
- Mỗi dòng có ảnh cắt, ô sửa văn bản, độ tin cậy; dòng dưới 80% được tô vàng. Có nút khôi phục bản gốc.
- Tab Toàn văn để sửa cả đoạn. Sao chép, tải `.txt`, tải `.json` (kèm toạ độ, độ tin cậy và bản đã sửa).
- Thanh tiến trình theo 4 bước của pipeline: tìm vùng chữ, ghép theo dòng, nhận dạng, ghép văn bản; kèm thời gian từng phần.

## Hợp đồng API

Đổi địa chỉ backend bằng `NEXT_PUBLIC_OCR_API_URL` trong `apps/web/.env.local`, ví dụ `http://192.168.1.20:8000`
(khi đó thêm địa chỉ web vào `OCR_CORS_ORIGINS` hoặc `OCR_WEB_ORIGINS` của backend). Web gửi:

```
POST {NEXT_PUBLIC_OCR_API_URL}/api/v1/ocr      (multipart/form-data)
  image  tệp ảnh
  mode   "printed" | "handwritten"
  model  "crnn" | "transformer" | "moe_aux_ctc" | "moe_position_attention"
```

API chọn checkpoint gốc cho `printed` và checkpoint full fine-tuned cho `handwritten` (hai bản MoE hỗ trợ `printed`). Xem chi tiết tại [hợp đồng API](../api/README.md).

Frontend chờ JSON đúng kiểu `OcrResponse` trong `lib/types.ts`:

```json
{
  "image": { "width": 1400, "height": 980 },
  "lines": [
    {
      "id": "line-1",
      "polygon": [[110, 90], [480, 90], [480, 150], [110, 150]],
      "text": "Truyện Kiều",
      "confidence": 0.96,
      "finished": true,
      "no_eos": false
    }
  ],
  "text": "Truyện Kiều",
  "timing": { "detection_ms": 12, "recognition_ms": 340, "total_ms": 352 },
  "model": { "id": "crnn_printed", "name": "crnn", "mode": "printed", "version": "original-epoch-15" },
  "device": "cpu",
  "detector": "paddle"
}
```

`GET /api/v1/models` cho biết model nào dùng được với từng kiểu chữ. Lỗi trả mã HTTP khác 2xx với
`{"detail": "..."}`, web hiện nguyên nội dung `detail`.

## Cấu trúc

```text
app/
  layout.tsx          # font Be Vietnam Pro + Literata (tự host, có bộ ký tự tiếng Việt)
  page.tsx
  globals.css         # token màu, giao diện sáng/tối
components/
  Workbench.tsx       # trạng thái chung: ảnh, thiết lập, kết quả, các dòng đã sửa
  ImageStage.tsx      # vùng ảnh: kéo thả, khung dòng, đánh số
  ResultPanel.tsx     # danh sách dòng, toàn văn, sao chép/tải xuống
  PipelineStatus.tsx  # 4 bước pipeline và thời gian
lib/
  types.ts            # hợp đồng API giữa web và backend
  ocrClient.ts        # gọi backend (mặc định localhost:8000) hoặc mô phỏng khi NEXT_PUBLIC_OCR_API_URL=mock
  mockOcr.ts          # bộ OCR mô phỏng (chỉ dùng ở chế độ mock)
  lineDetect.ts       # tìm dòng đơn giản cho chế độ mô phỏng
  image.ts            # cắt ảnh dòng, kiểm tra tệp, tải xuống
  samples.ts          # ảnh mẫu và văn bản đúng
public/samples/       # ảnh mẫu
```

Ảnh mẫu `truyen-kieu.png` là 8 câu mở đầu Truyện Kiều (Nguyễn Du, thuộc phạm vi công cộng);
`thong-bao.jpg` là thông báo giả lập, có nền không đều và nhiễu như ảnh chụp.
