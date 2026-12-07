# Web demo: nhận dạng đoạn văn tiếng Việt

Frontend Next.js (React + TypeScript) cho phần 3 của đề xuất: người dùng tải ảnh đoạn văn,
xem khung từng dòng trên ảnh, sửa văn bản nhận dạng, rồi sao chép hoặc tải TXT/JSON.

Khi chưa cấu hình URL backend, web chạy **chế độ mô phỏng**. Khung dòng được tìm bằng một thuật toán đơn giản
ngay trên trình duyệt (phân ngưỡng Otsu + chiếu ngang, xem `lib/lineDetect.ts`); văn bản là văn bản
đúng của ảnh mẫu, hoặc chữ giữ chỗ với ảnh bạn tải lên.

## Chạy

Cần Node.js 20.9 trở lên.

```bash
cd apps/web
npm install
npm run dev        # http://localhost:3000
```

Bản build: `npm run build && npm start`. Kiểm tra kiểu: `npm run typecheck`.

## Tính năng

- Tải ảnh bằng nút chọn tệp, kéo thả vào khung, hoặc dán bằng Ctrl+V. Có 2 ảnh mẫu trong `public/samples/`.
- Chọn kiểu chữ (chữ in / chữ viết tay) và kiến trúc nhận dạng.
- Ảnh hiện khung từng dòng, đánh số theo thứ tự đọc. Rê chuột hoặc bấm vào khung sẽ làm nổi dòng tương ứng ở danh sách, và ngược lại.
- Mỗi dòng có ảnh cắt, ô sửa văn bản, độ tin cậy; dòng dưới 80% được tô vàng. Có nút khôi phục bản gốc.
- Tab Toàn văn để sửa cả đoạn. Sao chép, tải `.txt`, tải `.json` (kèm toạ độ, độ tin cậy và bản đã sửa).
- Thanh tiến trình theo 4 bước của pipeline: tìm vùng chữ, ghép theo dòng, nhận dạng, ghép văn bản; kèm thời gian từng phần.

## Nối với backend thật

Backend dùng chung của nhóm nằm ở [apps/api](../api/README.md). Chạy FastAPI từ thư mục gốc repo. Frontend trao đổi qua HTTP và có thể chạy trên máy khác.

Tạo `apps/web/.env.local`:

```bash
NEXT_PUBLIC_OCR_API_URL=http://localhost:8000
```

Khởi động lại `npm run dev` sau khi đổi URL. Nếu hai dịch vụ chạy trên hai máy, đặt URL theo địa chỉ máy backend và khai báo origin của web bằng `OCR_WEB_ORIGINS` phía API.

1. Đọc `GET /api/v1/models` để lấy bốn lựa chọn CRNN gốc, Transformer OCR gốc, CRNN fine-tuned và Transformer OCR fine-tuned. Dùng `label` để hiển thị, `id` để lưu lựa chọn và `available` để bật hoặc tắt mục.
2. Khi bấm nhận dạng, gửi `image`, `mode` và `model` qua `POST /api/v1/ocr`. Lấy `mode` và `name` của lựa chọn từ danh sách phía API.
3. Dùng `text` để hiển thị toàn văn, `lines[].polygon` để vẽ vùng trên ảnh đã áp dụng EXIF và `lines[].no_eos` để đánh dấu vùng Transformer OCR chạm giới hạn sinh chữ.
4. Bản demo hiện còn danh sách model tĩnh dành cho mock. Khi tích hợp, nối selector thật với catalog API và cập nhật kiểu dữ liệu trong `lib/types.ts`.

Hợp đồng, JSON mẫu và hàm gọi TypeScript được duy trì ở một chỗ. [Tích hợp API](../api/README.md#gọi-từ-frontend)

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
  ocrClient.ts        # chọn mô phỏng hoặc gọi backend theo NEXT_PUBLIC_OCR_API_URL
  mockOcr.ts          # bộ OCR mô phỏng
  lineDetect.ts       # tìm dòng đơn giản cho chế độ mô phỏng
  image.ts            # cắt ảnh dòng, kiểm tra tệp, tải xuống
  samples.ts          # ảnh mẫu và văn bản đúng
public/samples/       # ảnh mẫu
```

Ảnh mẫu `truyen-kieu.png` là 8 câu mở đầu Truyện Kiều (Nguyễn Du, thuộc phạm vi công cộng);
`thong-bao.jpg` là thông báo giả lập, có nền không đều và nhiễu như ảnh chụp.
