# Nhóm 11 · OCR tiếng Việt

Dự án nhận dạng văn bản từ ảnh dòng chữ. Phase 1 huấn luyện bốn model từ đầu trên chữ in. Phase 2 full fine-tune CRNN và Transformer OCR trên chữ viết tay.

## Phase 1 · So sánh bốn model chữ in

| Model | Notebook train từ đầu | CER Stage 1 ↓ | CER External 25k ↓ | WER External 25k ↓ | Dòng đúng External 25k ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| CRNN | [Colab trên Drive](https://drive.google.com/file/d/1ahz6xd5UTnRa34A0kZO2eP08ogfbGxi2/view) | **0,51%** | **6,38%** | 15,09% | 72,21% |
| Transformer OCR | [Colab trên Drive](https://drive.google.com/file/d/1UuXzTuopPMGEq1TwzwInaeVNm_9VfQhn/view) | 11,05% | 8,74% | **12,78%** | **76,72%** |
| MoE + Auxiliary CTC | [Kaggle](notebooks/Pipeline%20B%20-%20Auxiliary%20CTC%20-%20Kaggle%20Offline.ipynb) | 9,68% | 9,59% | 15,93% | 71,64% |
| MoE + Position Attention | [Kaggle](notebooks/Pipeline%20B%20-%20Position%20Attention%20-%20Kaggle%20Offline.ipynb) | 13,52% | 10,53% | 17,05% | 69,68% |

Các điểm lấy từ dòng `all` của hai bảng test. CRNN đứng đầu theo CER trên External 25k. Transformer OCR đứng đầu theo WER và tỷ lệ đúng nguyên dòng trên tập này. Đây là cơ sở chọn hai model cho Phase 2. [Bảng Stage 1](OCR_eval_4_models/20261130_202307_259488/stage1/comparison_test.csv) · [Bảng External 25k](OCR_eval_4_models/20261130_202307_259488/external_25k/comparison_test.csv)

- Chạy lại đánh giá bốn checkpoint bằng [notebook Colab T4](notebooks/Test%204%20OCR%20Models%20-%20Colab%20T4.ipynb) hoặc [notebook Kaggle offline](notebooks/Compare%204%20OCR%20Models%20-%20Kaggle%20Offline.ipynb).
- Đối chiếu epoch, đường dẫn và SHA-256 trong [danh sách checkpoint](OCR_eval_4_models/20261130_202307_259488/checkpoints.json). Thiết lập tiền xử lý, precision và giới hạn giải mã nằm trong [cấu hình đánh giá](OCR_eval_4_models/20261130_202307_259488/test_protocol.json).
- Hai notebook MoE có hướng dẫn riêng cho [Auxiliary CTC](README_KAGGLE_B_AUX_CTC.md) và [Position Attention](README_KAGGLE_B_POSITION_ATTENTION.md).
- Xem [notebook đã chạy và log Kaggle](notebooks/executed/phase1/README.md) của hai model MoE.

## Phase 2 · Full fine-tuning trên chữ viết tay

Chuẩn bị một gói dữ liệu chung từ InkData, UIT-HWDB và VietHTR, gồm 67.281 dòng train và 7.484 dòng validation. Xem [notebook và hướng dẫn chuẩn bị dữ liệu](notebooks/handwriting_data/README.md).

| Model | Notebook full fine-tuning | Thư mục lượt chạy trên Drive | Checkpoint tốt nhất | Tổng kết |
| --- | --- | --- | --- | --- |
| CRNN | [Colab](notebooks/crnn_finetune/01_full_crnn_colab.ipynb) | `crnn_handwriting_runs/full/` | `best_merged.pt` | `result.json` |
| Transformer OCR | [Colab](notebooks/transformer_ocr_finetune/01_full_transformer_ocr_colab.ipynb) | `transformer_ocr_handwriting_runs/full/` | `best_macro_cer.pt` | `results.json` |

Dùng checkpoint Phase 1 làm điểm khởi đầu. Mỗi lượt chọn epoch theo macro CER trên validation chữ viết tay. Để tái lập, dùng cùng gói dữ liệu và giữ `RESUME_DIR = None` khi chạy mới. Để chạy tiếp, trỏ biến này vào thư mục chứa `last.pt` của lượt tương ứng.

Khi viết báo cáo Phase 2, lấy macro CER và CER theo từng nguồn từ JSON tổng kết. Dùng `baseline.json` nếu muốn so với checkpoint gốc trên cùng validation. Đây là kết quả **validation chữ viết tay**. Bảng **External 25k** ở Phase 1 ghi điểm test của checkpoint chữ in.

Ảnh, split, gói chữ viết tay và checkpoint được lưu trên Drive. Mount tài khoản có quyền truy cập khi chạy trên Colab. [Thư mục dự án](https://drive.google.com/drive/folders/1niiF0KBVzZC7qm3MAbUub7TtWCz9HUr0?usp=sharing)

## Web demo

Giao diện nhận dạng đoạn văn nằm ở `apps/web` (Next.js + TypeScript). Hiện chạy chế độ mô phỏng,
chưa cần model; khi backend FastAPI sẵn sàng, đặt `NEXT_PUBLIC_OCR_API_URL` để nối vào.
Hợp đồng API và cách chạy: [apps/web/README.md](apps/web/README.md).

```bash
cd apps/web
npm install
npm run dev   # http://localhost:3000
```
