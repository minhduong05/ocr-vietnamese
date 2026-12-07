# Nhóm 11 · OCR tiếng Việt

Hệ thống đọc chữ in và chữ viết tay từ ảnh trang. Người dùng chọn loại chữ và model, nhận văn bản cùng tọa độ từng vùng để xem chữ nhận dạng ngay trên ảnh.

Phase 1 huấn luyện bốn kiến trúc trên ảnh dòng chữ in. Phase 2 full fine-tune CRNN và Transformer OCR trên chữ viết tay, đánh giá mức giữ được trên chữ in, rồi đưa hai phiên bản của mỗi kiến trúc vào API. [Google Drive của nhóm](https://drive.google.com/drive/folders/1niiF0KBVzZC7qm3MAbUub7TtWCz9HUr0?usp=drive_link)

## Pipeline nhận dạng ảnh trang

```mermaid
---
config:
  flowchart:
    nodeSpacing: 24
    rankSpacing: 26
---
flowchart TB
    Upload(["Ảnh trang + lựa chọn model"]) --> Http["FastAPI · kiểm tra ảnh, xoay EXIF"]
    Http --> Detect["PP-OCRv6 Medium · tìm vùng chữ"]
    Detect --> Crop["OpenCV · cắt và nắn vùng"]
    Crop --> Route{"Checkpoint OCR"}

    subgraph Printed["Chữ in"]
        PC["CRNN gốc"]
        PT["Transformer OCR gốc"]
    end
    subgraph Handwritten["Chữ viết tay"]
        HC["CRNN fine-tuned"]
        HT["Transformer OCR fine-tuned"]
    end
    Route --> PC & PT & HC & HT
    PC & PT & HC & HT --> Merge["Ghép văn bản theo thứ tự đọc"]
    Merge --> Output(["JSON · văn bản, vùng chữ, độ tin cậy"])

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

Mỗi yêu cầu dùng một checkpoint. CRNN giải mã CTC greedy. Transformer OCR sinh greedy đến EOS hoặc chạm giới hạn 342 bước. Backend trả đa giác theo ảnh đã xoay để web vẽ overlay. Ảnh dòng dùng lúc huấn luyện và chấm benchmark được chuẩn bị sẵn, còn ảnh trang demo đi qua bước phát hiện và cắt vùng.

## Tích hợp frontend

Frontend Next.js/React và backend Python chạy thành hai dịch vụ. **FastAPI + Uvicorn** phục vụ HTTP và OpenAPI, **PyTorch + Transformers** chạy model, **Pillow + OpenCV** đọc ảnh và xử lý vùng chữ. Frontend lấy danh sách qua `GET /api/v1/models`, sau đó gửi ảnh cùng lựa chọn qua `POST /api/v1/ocr`. [Hợp đồng API và ví dụ TypeScript](apps/api/README.md#gọi-từ-frontend) · [Hướng dẫn frontend](apps/web/README.md#nối-với-backend-thật)

Tại thư mục gốc repo, dùng Python 3.11 trở lên.

```bash
python -m pip install -r apps/api/requirements.txt gdown
python scripts/fetch_api_checkpoints.py
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

Script chỉ lấy bốn checkpoint suy luận vào `checkpoints/`. Dùng `--drive-root "đường/dẫn/Hoc_sau_project"` nếu bạn đã đồng bộ Drive về máy. Dataset phục vụ huấn luyện và benchmark nằm trên Drive. Xem [cấu hình checkpoint](configs/ocr_checkpoints.json) và [hợp đồng API, cấu hình CORS và ví dụ gọi](apps/api/README.md).

| Loại chữ (`mode`) | `model=crnn` | `model=transformer` |
| --- | --- | --- |
| `printed` | CRNN gốc, epoch 15 | Transformer OCR gốc, epoch 14 |
| `handwritten` | CRNN full fine-tuned, epoch 76 | Transformer OCR full fine-tuned, epoch 45 |

## Hai luồng công việc trong repo

- **Tái lập nghiên cứu.** Chuẩn bị split từ dữ liệu trên Drive, train hoặc fine-tune trên Colab/Kaggle, rồi chấm trên các tập đã chốt. Số liệu dùng trong báo cáo nằm cùng cấu hình benchmark và lịch sử huấn luyện. [Notebook](notebooks/) · [Bảng kết quả](reports/)
- **Chạy demo.** Cài bốn checkpoint đã chọn vào `checkpoints/`, khởi động API, rồi gọi từ web hoặc thử từng ảnh trên Colab. Mã suy luận tải trọng số khi có yêu cầu đầu tiên. [Backend](apps/api/) · [Pipeline Python](src/pipeline/) · [Demo Colab](notebooks/demo/)

## Dữ liệu và Drive

Trên Colab, thêm thư mục nhóm vào My Drive bằng shortcut có tên `Hoc_sau_project`, rồi mount Drive trong notebook. Các đường dẫn dưới đây tính từ thư mục nhóm. Giữ split đã chốt để tái lập mốc trong báo cáo.

| Tài nguyên | Vị trí trên Drive | Dùng cho |
| --- | --- | --- |
| Bộ ảnh gốc Phase 1 | [DATA/ocr_dataset.zip](https://drive.google.com/file/d/1PTFSlEBqPHhA6gsAqDKoLX81GP0fMQVZ/view) | Train và chấm chữ in |
| Metadata và split chữ in | [DATA/ocr_metadata.parquet](https://drive.google.com/file/d/1RRQ1UNeCEdnwLDDmTXyejMEQzps7SiVT/view) · [DATA/stage1_printed_splits/](https://drive.google.com/drive/folders/1IYJ1ef2BfQrCxWAmHuuDh5PEwANsvpA2) | Notebook tạo split dùng metadata. Các notebook train/test dùng split, vocab và data card đã xuất |
| External 25k | [DATA/external_ocr_test_25k.zip](https://drive.google.com/file/d/131Mf3tmaM37omqQWgUUaUucbNpcBHufR/view) | Test độc lập chữ in |
| Nguồn chữ viết tay | [handwriting_input/](https://drive.google.com/drive/folders/1ApOjuIFp_Ruup3R9kjvGxHt00M7ejOgH) | InkData, UIT-HWDB-Line, VietHTR-Line |
| Gói chữ viết tay đã chia | [handwriting_train_val.zip](https://drive.google.com/file/d/1pbGTd07YGvNRhl21w318sT09MIq5-_6T/view) | 67.281 dòng train, 7.484 dòng validation |
| Checkpoint và output huấn luyện | [Drive của nhóm](https://drive.google.com/drive/folders/1niiF0KBVzZC7qm3MAbUub7TtWCz9HUr0?usp=drive_link) | Đường dẫn và SHA-256 trong hồ sơ checkpoint dưới đây |

Để chạy trên Kaggle offline, gắn ZIP ảnh và thư mục split hoặc ZIP chứa split qua **Add Input**. Repo có script tải và đóng gói VietHTR-Line nếu cần tạo lại dữ liệu đầu vào trên máy. Ảnh, nhãn từng dòng, dự đoán chi tiết và trọng số lớn lưu trên Drive hoặc máy chạy. [Script chuẩn bị VietHTR](scripts/data/prepare_viethtr.py) · [Quy trình làm sạch và chia theo nhóm](notebooks/data/handwriting.md) · [Báo cáo khám phá dữ liệu](reports/phase2/handwriting/eda.pdf)

## Phase 1 · Huấn luyện và đánh giá chữ in

| Model | Notebook train từ đầu | CER Stage 1 ↓ | CER External 25k ↓ | WER External 25k ↓ | Exact match External 25k ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| CRNN | [Colab](notebooks/train/phase1/crnn_colab.ipynb) | **0,51%** | **6,38%** | 15,09% | 72,21% |
| Transformer OCR | [Colab](notebooks/train/phase1/transformer_ocr_colab.ipynb) | 11,05% | 8,74% | **12,78%** | **76,72%** |
| MoE + Auxiliary CTC | [Kaggle](notebooks/train/phase1/Pipeline%20B%20-%20Auxiliary%20CTC%20-%20Kaggle%20Offline.ipynb) | 9,68% | 9,59% | 15,93% | 71,64% |
| MoE + Position Attention | [Kaggle](notebooks/train/phase1/Pipeline%20B%20-%20Position%20Attention%20-%20Kaggle%20Offline.ipynb) | 13,52% | 10,53% | 17,05% | 69,68% |

Số liệu từ dòng `all` của lượt `20261130_202307_259488`. CRNN có CER thấp nhất trên External 25k. Transformer OCR có WER thấp nhất và exact match cao nhất trên cùng tập. Nhóm chọn hai model này để fine-tune. [Stage 1](reports/phase1/stage1/comparison_test.csv) · [External 25k](reports/phase1/external_25k/comparison_test.csv) · [Checkpoint và mã băm](reports/phase1/checkpoints.json) · [Cấu hình test](reports/phase1/test_protocol.json)

Xem [data card](reports/phase1/data_card.json), [quy trình tạo split và gắn dữ liệu Kaggle](notebooks/data/stage1.md) và [notebook tạo External 25k](notebooks/data/prepare_external_25k_colab.ipynb). Notebook Transformer OCR gốc lưu log của lần chạy T4 có lỗi FP16; khi train lại trên L4/A100, dùng BF16 và tên lượt chạy mới. Các bảng điểm ở trên lấy từ checkpoint tốt nhất đã lưu trên Drive.

Chạy lại bằng [Colab T4](notebooks/evaluate/Test%204%20OCR%20Models%20-%20Colab%20T4.ipynb) hoặc [Kaggle offline](notebooks/evaluate/Compare%204%20OCR%20Models%20-%20Kaggle%20Offline.ipynb). Xem thêm [hướng dẫn Auxiliary CTC](notebooks/train/phase1/auxiliary_ctc.md), [Position Attention](notebooks/train/phase1/position_attention.md) và [các phiên MoE đã chạy](notebooks/train/phase1/executed_moe/README.md).

## Phase 2 · Chữ viết tay và demo

| Model | Notebook | Best epoch | Macro CER validation chữ viết tay ↓ | Kết quả |
| --- | --- | ---: | ---: | --- |
| CRNN Full | [Colab](notebooks/fine_tune/01_full_crnn_colab.ipynb) | 76 | 5,43% | [Result](reports/phase2/handwriting/crnn/result.json) |
| Transformer OCR Full | [Colab](notebooks/fine_tune/02_full_transformer_ocr_colab.ipynb) | 45 | 4,67% | [Results](reports/phase2/handwriting/transformer/results.json) |

Cả hai dùng checkpoint Phase 1, gói chữ viết tay chung và chọn best theo trung bình CER của ba nguồn validation. Chạy mới để `RESUME_DIR = None`. Để tiếp tục, trỏ `RESUME_DIR` tới thư mục lượt chạy chứa `last.pt`. [Hướng dẫn fine-tune](notebooks/fine_tune/README.md)

Khi viết báo cáo, dùng `baseline.json` và `result.json` hoặc `results.json` để đối chiếu trước/sau trên validation chữ viết tay. Dùng riêng benchmark chữ in để đo mức giữ được trên dữ liệu cũ.

| Benchmark | Kết quả để trích |
| --- | --- |
| Hai bản fine-tuned trên test chữ in | [Stage 1, 54.828 dòng](reports/phase2/printed/stage1/comparison_test.csv) · [External 25k](reports/phase2/printed/external_25k/comparison_test.csv) · Trước/sau [Stage 1](reports/phase2/printed/stage1/before_after.csv) và [External 25k](reports/phase2/printed/external_25k/before_after.csv) · [Cấu hình](reports/phase2/printed/test_protocol.json) · [Notebook](notebooks/evaluate/Test%202%20Fine-tuned%20OCR%20Models%20-%20Colab%20A100.ipynb) |
| Greedy và beam fallback của Transformer OCR | [Stage 1](reports/phase2/transformer_eos/stage1_test/comparison.csv) · [External 25k](reports/phase2/transformer_eos/external_25k/comparison.csv) · [Validation chữ viết tay](reports/phase2/transformer_eos/handwriting_val/comparison.csv) · [Notebook](notebooks/evaluate/Benchmark%20Transformer%20OCR%20EOS%20-%20Colab.ipynb) |

Trên External 25k của benchmark EOS, beam giảm CER từ 8,67% xuống 7,08% nhưng số ký tự mất cuối dòng tăng từ 3.125 lên 3.836. Trên validation chữ viết tay, greedy sinh EOS đủ 7.484 dòng. Web dùng greedy cho cả hai phiên bản Transformer OCR.

Để thử ảnh riêng, chạy setup một lần trong [notebook demo pipeline](notebooks/demo/Test%20OCR%20Phase%202%20on%20Your%20Images%20-%20Colab.ipynb), rồi chỉ chạy lại ô **OCR ảnh mới** mỗi khi đổi ảnh hoặc model. Notebook hiển thị khung detector, ảnh cắt, kết quả từng vùng và văn bản ghép.
