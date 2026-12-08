# Nhóm 11 · OCR tiếng Việt

Hệ thống nhận dạng chữ in và chữ viết tay tiếng Việt từ ảnh trang hoàn chỉnh. Người dùng chọn loại chữ (`printed` / `handwritten`) và kiến trúc (`crnn` / `transformer`) để nhận văn bản cùng tọa độ đa giác từng vùng chữ hiển thị trực tiếp lên ảnh. [Google Drive của nhóm](https://drive.google.com/drive/folders/1niiF0KBVzZC7qm3MAbUub7TtWCz9HUr0?usp=drive_link)

- **Stage 1 (Chữ in):** Huấn luyện từ đầu và đối chuẩn bốn kiến trúc trên ảnh dòng chữ in, chọn hai model tốt nhất để chuyển giai đoạn.
- **Stage 2 (Chữ viết tay & triển khai):** Full fine-tune CRNN và Transformer OCR trên dữ liệu chữ viết tay gộp từ ba nguồn, đo mức giữ lại trên chữ in, đánh giá giải mã EOS và đóng gói bốn checkpoint vào API phục vụ frontend.

## Cấu trúc pipeline

```mermaid
---
config:
  flowchart:
    nodeSpacing: 24
    rankSpacing: 26
---
flowchart TB
    Upload(["Ảnh trang + lựa chọn mode/model"]) --> Http["1. FastAPI · kiểm tra ảnh, xoay EXIF"]
    Http --> Detect["2. PP-OCRv6 Medium · phát hiện vùng chữ"]
    Detect --> Crop["3. OpenCV · cắt và nắn phối cảnh 4 góc"]
    Crop --> Route{"4. Định tuyến checkpoint OCR"}

    subgraph Printed["Chữ in (mode=printed)"]
        PC["CRNN gốc · epoch 15"]
        PT["Transformer OCR gốc · epoch 14"]
    end
    subgraph Handwritten["Chữ viết tay (mode=handwritten)"]
        HC["CRNN fine-tuned · epoch 76"]
        HT["Transformer OCR fine-tuned · epoch 45"]
    end
    Route --> PC & PT & HC & HT
    PC & PT & HC & HT --> Merge["5. Sắp xếp thứ tự đọc & ghép văn bản"]
    Merge --> Output(["JSON · text, polygon, confidence, timing"])

    classDef boundary fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef processing fill:#eef2ff,stroke:#6366f1,color:#312e81
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef printed fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef handwritten fill:#fce7f3,stroke:#db2777,color:#831843
    class Upload,Output boundary
    class Http,Detect,Crop,Merge processing
    class Route decision
    class PC,PT printed
    class HC,HT handwritten
    style Printed fill:#f0fdf4,stroke:#86efac,color:#14532d
    style Handwritten fill:#fdf2f8,stroke:#f9a8d4,color:#831843
```

1. **Tiền xử lý (`apps/api/main.py`, `src/pipeline/detector.py`):** Kiểm tra định dạng JPG/PNG/WebP/BMP (tối đa 10 MiB, 20 triệu pixel), xoay đúng hướng EXIF và làm phẳng kênh alpha lên nền trắng.
2. **Phát hiện & nắn vùng chữ (`src/pipeline/detector.py`):** `PP-OCRv6 Medium` tìm các tứ giác chứa chữ; OpenCV chuẩn hóa 4 đỉnh theo chiều kim đồng hồ và nắn phối cảnh (`warpPerspective`) thành ảnh dòng xám. Có chế độ `OCR_DETECTOR=projection` (chiếu ngang) để thử nhanh luồng API trên ảnh một cột.
3. **Nhận dạng dòng chữ (`src/pipeline/recognizer.py`):** Đưa ảnh dòng về chiều cao 64 px (stride 4, tối đa 3.200 px) rồi chạy một trong bốn checkpoint từ [configs/ocr_checkpoints.json](configs/ocr_checkpoints.json). CRNN giải mã CTC greedy; Transformer OCR sinh greedy đến `<eos>` hoặc tối đa 342 bước.
4. **Hậu xử lý & phản hồi:** Chuẩn hóa văn bản Unicode NFC, sắp xếp các vùng theo thứ tự đọc từ trên xuống dưới, trái sang phải, rồi trả về JSON kèm tọa độ đa giác theo ảnh đã xoay để frontend vẽ overlay.

> Ảnh dòng dùng khi huấn luyện và chấm benchmark đi thẳng vào bộ nhận dạng; ảnh trang demo đi qua đầy đủ 5 bước của pipeline trên.

## Stage 1 · Huấn luyện và đánh giá chữ in

Bốn kiến trúc được huấn luyện từ đầu trên tập Stage 1 (426.167 dòng train, 55.312 dòng validation) và chấm thống nhất trên tập test nội bộ Stage 1 (54.828 dòng) cùng tập kiểm thử độc lập External 25k (25.000 dòng, gồm ảnh sạch và ảnh suy giảm thực tế).

| Model | Notebook train | CER Stage 1 ↓ | Exact match Stage 1 ↑ | CER External 25k ↓ | WER External 25k ↓ | Exact match External 25k ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **CRNN** | [Colab](notebooks/train/phase1/crnn_colab.ipynb) | **0,51%** | **94,13%** | **6,38%** | 15,09% | 72,21% |
| **Transformer OCR** | [Colab](notebooks/train/phase1/transformer_ocr_colab.ipynb) | 11,05% | 92,02% | 8,74% | **12,78%** | **76,72%** |
| MoE + Auxiliary CTC | [Kaggle](notebooks/train/phase1/Pipeline%20B%20-%20Auxiliary%20CTC%20-%20Kaggle%20Offline.ipynb) | 9,68% | 92,12% | 9,59% | 15,93% | 71,64% |
| MoE + Position Attention | [Kaggle](notebooks/train/phase1/Pipeline%20B%20-%20Position%20Attention%20-%20Kaggle%20Offline.ipynb) | 13,52% | 93,23% | 10,53% | 17,05% | 69,68% |

**Lý do lựa chọn sau Stage 1:**
- Chọn **CRNN** vì đạt CER thấp nhất trên cả Stage 1 (0,51%) và External 25k (6,38%), không gặp lỗi thiếu `<eos>` và suy luận nhẹ.
- Chọn **Transformer OCR** vì đạt WER thấp nhất (12,78%) và Exact match cao nhất (76,72%) trên tập độc lập External 25k nhờ khả năng mô hình hóa ngữ cảnh chuỗi.
- Không đưa hai biến thể MoE sang Stage 2 vì cả CER, WER lẫn Exact match trên External 25k đều thấp hơn CRNN và Transformer OCR dù kiến trúc nặng hơn.

Số liệu lấy từ dòng `all` của lượt chấm `20261130_202307_259488`. Chi tiết: [Stage 1](reports/phase1/stage1/comparison_test.csv) · [External 25k](reports/phase1/external_25k/comparison_test.csv) · [Data card](reports/phase1/data_card.json) · [Checkpoint & SHA-256](reports/phase1/checkpoints.json) · [Cấu hình test](reports/phase1/test_protocol.json) · [Đánh giá Colab T4](notebooks/evaluate/Test%204%20OCR%20Models%20-%20Colab%20T4.ipynb) · [Kaggle offline](notebooks/evaluate/Compare%204%20OCR%20Models%20-%20Kaggle%20Offline.ipynb).

> Notebook Transformer OCR gốc lưu log lần chạy T4 gặp lỗi FP16; khi huấn luyện lại trên L4/A100, bật BF16 và đổi tên lượt chạy. Xem thêm [hướng dẫn split Stage 1](notebooks/data/stage1.md), [Auxiliary CTC](notebooks/train/phase1/auxiliary_ctc.md), [Position Attention](notebooks/train/phase1/position_attention.md) và [các phiên MoE đã chạy](notebooks/train/phase1/executed_moe/README.md).

## Stage 2 · Fine-tune chữ viết tay, giữ chữ in và giải mã EOS

### 1. Full fine-tune trên dữ liệu chữ viết tay

Hai model chọn từ Stage 1 được full fine-tune trên 67.281 dòng train chữ viết tay (gộp từ UIT-HWDB-Line, VietHTR-Line và InkData) và chọn best checkpoint theo Macro CER trên 7.484 dòng validation (725 UIT-HWDB · 6.025 VietHTR · 734 InkData).

| Model | Notebook | Best epoch | Macro CER trước → sau ↓ | UIT-HWDB CER ↓ | VietHTR CER ↓ | InkData CER ↓ | Kết quả |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| CRNN Full | [Colab](notebooks/fine_tune/01_full_crnn_colab.ipynb) | 76 | 63,78% → **5,43%** | 2,54% | **5,58%** | 8,17% | [Baseline](reports/phase2/handwriting/crnn/baseline.json) · [Result](reports/phase2/handwriting/crnn/result.json) |
| Transformer OCR Full | [Colab](notebooks/fine_tune/02_full_transformer_ocr_colab.ipynb) | 45 | 59,70% → **4,67%** | **1,85%** | 5,62% | **6,54%** | [Baseline](reports/phase2/handwriting/transformer/baseline.json) · [Results](reports/phase2/handwriting/transformer/results.json) |

### 2. Đánh giá mức suy giảm trên chữ in sau fine-tune

Kiểm tra hai checkpoint fine-tuned trên các tập chữ in cũ (dòng `all`) để đo hiện tượng quên kiến thức (catastrophic forgetting):

| Model fine-tuned | Stage 1 CER (trước → sau) ↓ | Stage 1 Exact match (trước → sau) ↑ | External 25k CER (trước → sau) ↓ | External 25k Exact match (trước → sau) ↑ |
| --- | ---: | ---: | ---: | ---: |
| CRNN Full | 0,51% → 10,72% | 94,13% → 34,22% | 6,38% → 7,12% | 72,21% → 55,72% |
| Transformer OCR Full | 11,05% → 10,73% | 92,02% → 52,21% | 8,74% → 8,38% | 76,72% → 64,40% |

Chi tiết: [Trước/sau Stage 1](reports/phase2/printed/stage1/before_after.csv) · [Trước/sau External 25k](reports/phase2/printed/external_25k/before_after.csv) · [Cấu hình](reports/phase2/printed/test_protocol.json) · [Notebook đánh giá](notebooks/evaluate/Test%202%20Fine-tuned%20OCR%20Models%20-%20Colab%20A100.ipynb).

### 3. Benchmark giải mã Greedy và Beam fallback của Transformer OCR

| Tập đánh giá (số dòng) | Checkpoint | CER (Greedy → Beam) ↓ | Dòng `no_eos` (Greedy → Beam) ↓ | Ký tự mất cuối dòng (Greedy → Beam) ↓ |
| --- | --- | ---: | ---: | ---: |
| Stage 1 Test (54.828) | Bản gốc (epoch 14) | 10,96% → 10,01% | 981 → 860 | 241 → 325 |
| External 25k (25.000) | Bản gốc (epoch 14) | 8,67% → 7,08% | 44 → 4 | 3.125 → 3.836 |
| Validation chữ viết tay (7.484) | Fine-tuned (epoch 45) | 5,26% → 5,26% | 0 → 0 | 374 → 374 |

Chi tiết: [Stage 1](reports/phase2/transformer_eos/stage1_test/summary.csv) · [External 25k](reports/phase2/transformer_eos/external_25k/summary.csv) · [Validation chữ viết tay](reports/phase2/transformer_eos/handwriting_val/summary.csv) · [Notebook](notebooks/evaluate/Benchmark%20Transformer%20OCR%20EOS%20-%20Colab.ipynb).

**Lý do lựa chọn kiến trúc triển khai sau Stage 2:**
- **Giữ đủ 4 checkpoint trong API:** Full fine-tune giảm Macro CER chữ viết tay từ ~60–64% xuống 4,67%–5,43%, nhưng làm Exact match chữ in giảm 12–60 điểm %. Vì vậy hệ thống tách riêng hai bản gốc cho `mode=printed` và hai bản fine-tuned cho `mode=handwritten`.
- **Dùng greedy decoding làm mặc định:** Bản Transformer OCR fine-tuned đã sinh `<eos>` đầy đủ 7.484/7.484 dòng chữ viết tay; trên chữ in, beam fallback giúp giảm CER nhưng làm tăng số ký tự bị cắt mất ở cuối dòng và tốn thời gian suy luận hơn.

## Khởi động API và tích hợp frontend

Backend và frontend chạy tách thành hai dịch vụ giao tiếp qua HTTP. Từ thư mục gốc repo (Python 3.11+):

```bash
python -m pip install -r apps/api/requirements.txt gdown
python scripts/fetch_api_checkpoints.py
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

Script chỉ tải bốn checkpoint suy luận vào `checkpoints/` và kiểm tra SHA-256 (có thể dùng `--drive-root "đường/dẫn/Hoc_sau_project"` nếu đã đồng bộ Drive). Frontend đọc danh sách model qua `GET /api/v1/models` và gửi ảnh qua `POST /api/v1/ocr`.

| Loại chữ (`mode`) | `model=crnn` | `model=transformer` |
| --- | --- | --- |
| `printed` | `crnn_printed` · CRNN gốc (epoch 15) | `transformer_printed` · Transformer OCR gốc (epoch 14) |
| `handwritten` | `crnn_handwritten` · CRNN fine-tuned (epoch 76) | `transformer_handwritten` · Transformer OCR fine-tuned (epoch 45) |

Xem thêm [hợp đồng API, cấu hình CORS và ví dụ TypeScript](apps/api/README.md#gọi-từ-frontend) · [hướng dẫn web demo](apps/web/README.md#nối-với-backend-thật) · [cấu hình checkpoint](configs/ocr_checkpoints.json).

## Cấu trúc thư mục

```text
ocr-vietnamese/
├── apps/
│   ├── api/                # Backend FastAPI + Uvicorn phục vụ 4 checkpoint qua HTTP/OpenAPI
│   └── web/                # Frontend Next.js demo nối với apps/api
├── configs/
│   └── ocr_checkpoints.json # Khai báo ID, đường dẫn Drive, đường dẫn cục bộ và SHA-256 của 4 checkpoint
├── src/
│   ├── models/             # Kiến trúc PyTorch: CRNN, Transformer OCR và biến thể MoE/VietOCR
│   └── pipeline/           # Detector PP-OCRv6 Medium + OpenCV warp và LineRecognizer
├── scripts/
│   ├── fetch_api_checkpoints.py # Tải và xác thực 4 checkpoint suy luận vào checkpoints/
│   ├── data/prepare_viethtr.py  # Tải và đóng gói VietHTR-Line thành data/viet_htr.zip
│   └── build_*.py               # Script sinh báo cáo PDF EDA và dựng notebook Kaggle Pipeline B
├── notebooks/
│   ├── data/               # Chuẩn bị split chữ in (Stage 1), External 25k và chữ viết tay (Stage 2)
│   ├── eda/                # Khám phá dữ liệu chữ viết tay
│   ├── train/phase1/       # Huấn luyện từ đầu 4 kiến trúc Stage 1 (và log MoE đã chạy)
│   ├── fine_tune/          # Full fine-tune CRNN và Transformer OCR cho Stage 2
│   ├── evaluate/           # Đánh giá 4 model Stage 1, 2 model fine-tuned trên chữ in, benchmark EOS
│   └── demo/               # Chạy thử pipeline hoàn chỉnh trên ảnh tự chọn bằng Colab
├── reports/
│   ├── phase1/             # Data card, lịch sử huấn luyện và bảng kết quả Stage 1 + External 25k
│   └── phase2/             # Báo cáo EDA PDF, kết quả chữ viết tay, trước/sau chữ in và benchmark EOS
└── docs/
    └── proposal/           # Slide đề xuất ban đầu của nhóm
```

Các dữ liệu lớn (`data/`, `checkpoints/`, `VietHTR-line/`, `*.zip`, `*.pt`, `*.safetensors`, `tmp/`) không lưu trong Git mà đặt trên Google Drive hoặc máy chạy cục bộ.

## Dữ liệu trên Google Drive và tái lập

Trên Colab, thêm thư mục nhóm vào My Drive bằng shortcut tên `Hoc_sau_project` rồi mount Drive trong notebook. Để chạy Kaggle offline, gắn ZIP ảnh và thư mục/ZIP split qua **Add Input**.

| Tài nguyên | Vị trí trên Drive | Dùng cho |
| --- | --- | --- |
| Bộ ảnh gốc Stage 1 | [DATA/ocr_dataset.zip](https://drive.google.com/file/d/1PTFSlEBqPHhA6gsAqDKoLX81GP0fMQVZ/view) | Train và test chữ in |
| Metadata & split chữ in | [DATA/ocr_metadata.parquet](https://drive.google.com/file/d/1RRQ1UNeCEdnwLDDmTXyejMEQzps7SiVT/view) · [DATA/stage1_printed_splits/](https://drive.google.com/drive/folders/1IYJ1ef2BfQrCxWAmHuuDh5PEwANsvpA2) | Tạo và cố định split, vocab, data card Stage 1 |
| External 25k | [DATA/external_ocr_test_25k.zip](https://drive.google.com/file/d/131Mf3tmaM37omqQWgUUaUucbNpcBHufR/view) | Kiểm thử độc lập chữ in |
| Nguồn chữ viết tay | [handwriting_input/](https://drive.google.com/drive/folders/1ApOjuIFp_Ruup3R9kjvGxHt00M7ejOgH) | InkData, UIT-HWDB-Line, VietHTR-Line |
| Gói chữ viết tay đã chia | [handwriting_train_val.zip](https://drive.google.com/file/d/1pbGTd07YGvNRhl21w318sT09MIq5-_6T/view) | 67.281 dòng train, 7.484 dòng validation |
| Checkpoint & log huấn luyện | [Drive của nhóm](https://drive.google.com/drive/folders/1niiF0KBVzZC7qm3MAbUub7TtWCz9HUr0?usp=drive_link) | Trọng số theo đường dẫn và SHA-256 trong `reports/phase1/checkpoints.json` và `configs/ocr_checkpoints.json` |

Tài liệu tái lập liên quan: [Chuẩn bị dữ liệu chữ viết tay](notebooks/data/handwriting.md) · [Script đóng gói VietHTR](scripts/data/prepare_viethtr.py) · [Báo cáo EDA chữ viết tay](reports/phase2/handwriting/eda.pdf) · [Hướng dẫn fine-tune Stage 2](notebooks/fine_tune/README.md) · [Notebook demo Colab](notebooks/demo/Test%20OCR%20Phase%202%20on%20Your%20Images%20-%20Colab.ipynb).
