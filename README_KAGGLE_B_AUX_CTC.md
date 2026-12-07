# Pipeline B · CTC phụ trên Kaggle Offline

Dùng [notebook Auxiliary CTC](notebooks/Pipeline%20B%20-%20Auxiliary%20CTC%20-%20Kaggle%20Offline.ipynb). Notebook độc lập, mặc định train toàn bộ Pipeline B từ đầu.

## Thiết kế

VGG19-BN nhận ảnh xám cao 64 px. Encoder và decoder đều có 6 lớp. Cả 12 FFN dùng MoE với 3 expert riêng mỗi lớp, định tuyến Top-1. Dữ liệu và tiền xử lý Stage 1 dùng ảnh xám, bilinear, rộng tối đa 2240/3200 px, đệm trắng đến bội số 4 và chuẩn hóa 0,5/0,5.

Đầu ra encoder đi tới **decoder tự hồi quy** và một **đầu CTC phụ**. Nhánh CTC là lớp tuyến tính `256 → 230`, gồm 229 ký tự Stage 1 và blank. Loss tổng gồm cross-entropy, `0.2 × CTC loss`, loss cân bằng tải và router z-loss. CTC dùng log-probability FP32 và độ dài cột ảnh thật sau stride 4. BOS, EOS và PAD nằm ngoài chuỗi nhãn CTC. Nếu một dòng thiếu số cột cần để căn chỉnh chữ lặp, dòng đó vẫn góp vào loss decoder. [Nghiên cứu kết hợp CTC–Attention cho OCR dòng chữ](https://link.springer.com/article/10.1007/s44443-026-00970-6)

**Greedy của decoder** tạo toàn bộ dự đoán validation và test. Nhánh CTC cung cấp tín hiệu căn chỉnh trong lúc train. Hai head học từ encoder chung. Cấu hình này giữ tham số giải mã, split và tiêu chí chọn checkpoint như bản Position Attention.

## Chuẩn bị và gắn dữ liệu

1. Trên máy, tải `ocr_dataset.zip` (7,71 GB) và lấy `stage1_printed_splits_kaggle.zip` (18,3 MB). Vào **Kaggle → Datasets → New Dataset**, upload hai ZIP riêng và đợi Kaggle xử lý. Một Dataset Stage 1 dùng được cho cả Auxiliary CTC và Position Attention. [ZIP ảnh gốc](https://drive.google.com/file/d/1PTFSlEBqPHhA6gsAqDKoLX81GP0fMQVZ/view) · [Cấu trúc dữ liệu Stage 1](README_KAGGLE_PIPELINE_B.md#2-chuẩn-bị-hai-zip-trên-máy-tính)
2. Mở Kaggle Notebook trong phiên bạn có quyền dùng RTX PRO 6000. Với [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent), xem **Rules / Code Requirements** và **Session options** trong tài khoản để biết quyền input, GPU và thời lượng phiên. Notebook này lưu sản phẩm train OCR. [Kaggle Code Competitions](https://www.kaggle.com/docs/competitions)
3. Trong trình soạn notebook, mở **File → Import Notebook** và chọn file Auxiliary CTC đã tải. Mở **Input → Add Input → Datasets**, chọn Dataset Stage 1, rồi đặt **Internet Off** trong **Session options**. Các cell đọc từ `/kaggle/input`.
4. Giữ `SPLIT_DIR = None` và `IMAGE_SOURCE = None` để tự dò. Nếu notebook tìm nhiều kết quả, dùng **Copy path** để điền `SPLIT_DIR` đến thư mục chứa `train.txt` và `vocab_stage1.json`. Điền `IMAGE_SOURCE` đến ZIP ảnh gốc hoặc thư mục chứa trực tiếp sáu thư mục ảnh (`vi_00`, `vi_01`, `en_00`, `en_01`, `meta`, `random`).

## Chạy phiên đầu

| Bước | Thao tác | Log cần thấy |
| --- | --- | --- |
| Kiểm tra dữ liệu | Đặt `MODE = "check"`, chọn CPU nếu có, chạy tất cả cell | `Kiểm tra OK` và **536.307** đường dẫn ảnh được đối chiếu |
| Kiểm tra GPU và CTC | Chọn **RTX PRO 6000 96 GB**, Internet Off, đặt `MODE = "smoke"`, chạy tất cả cell | `CTC ... (n/batch dòng)`, `Greedy OK ... cache 342 bước` và peak VRAM |
| Train chính | Đặt `MODE = "train"`, lần đầu để `RESUME_DIR = None`, chọn **Save Version → Save & Run All** | Epoch, Macro-CER EMA, best step, LR và thời gian |

`EXPERIMENT` đã đặt là `"aux_ctc"` và `CTC_WEIGHT` mặc định là `0.2`. Output riêng của bản này là `/kaggle/working/vietocr_b_moe_aux_ctc/`. `ctc_loss`, `ctc_eligible` và `ctc_skipped` trong history giúp kiểm tra nhánh CTC. Đây là các số đo huấn luyện bổ sung. [Tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks#notebook-versions-and-containers)

`smoke` chạy tối đa 3 batch train rồi thử greedy trên một batch validation theo `EVAL_BATCH`. Nó cấp phát cache 342 bước và sinh tối đa 16 bước. Sau khi thấy `Greedy OK`, đổi `MODE` về `"train"` trước khi bấm **Save & Run All**.

Cấu hình khởi đầu dùng batch train 96, BF16, AdamW, warmup tối đa 500 bước lên LR `3e-4` và EMA. Validation lấy một mẫu cố định tối đa 1.536 dòng mỗi miền, tổng 5.428 dòng trong Stage 1.

## Epoch, lưu trạng thái và chạy tiếp

- `MAX_EPOCHS = None`. Một epoch đầy đủ đi qua 426.167 dòng. Giảm LR sau **2 epoch đầy đủ** chững. Mặc định dừng sau **5 epoch đầy đủ liên tiếp** mà Macro-CER không giảm hơn **0,03 điểm phần trăm**. Đặt `EARLY_PATIENCE = 10` trước phiên đầu nếu muốn chạy kiên nhẫn hơn.
- Notebook dùng **8 giờ 40 phút** cho chuẩn bị, train và validation, dành 20 phút cuối trong ngân sách 9 giờ để lưu output. Gần hết giờ, notebook chấm luôn mốc hiện tại nếu còn đủ thời gian. Checkpoint giữa epoch có thể được chọn làm best.
- `last.pt` lưu định kỳ khoảng mỗi 30 phút và sau validation. Tệp có trọng số model và CTC, EMA, optimizer, scheduler, RNG, bộ đếm dừng sớm và vị trí batch. `best_macro_cer.pt` lưu EMA tốt nhất. `run_summary.json` lưu nguyên nhân dừng và tiến độ.
- Mở **Output** của phiên đã hoàn tất. Gắn output qua **Add Input → Notebook Output Files**, hoặc tải cặp checkpoint rồi đưa vào Kaggle Dataset nếu phù hợp với thể lệ. Cần `last.pt` để chạy tiếp và kèm `best_macro_cer.pt` khi lượt trước đã có best.

```python
MODE = "train"
RESUME_DIR = Path("/kaggle/input/.../vietocr_b_moe_aux_ctc")
```

Trỏ `RESUME_DIR` đến thư mục thật có tệp. Giữ `CTC_WEIGHT`, thiết lập model và split từ phiên trước. Log `Tiếp tục epoch ...` cho biết batch sẽ chạy tiếp. Khi trạng thái cũ đã dừng sớm, notebook kết thúc theo kết luận đã lưu. [Gắn output phiên trước](https://www.kaggle.com/docs/notebooks#adding-data-sources)

Mở tab **Output** và xác nhận checkpoint đã được lưu trong phiên bản trước khi chuyển phiên. Khi runtime bị cắt đột ngột, dùng checkpoint mới nhất còn trong output đã lưu.

## Đọc kết quả

Chọn checkpoint bằng **Macro-CER validation trên vi/en/meta/random**, dùng EMA. Giữ **CER, WER, Exact Match và số dòng thiếu EOS** trên toàn bộ test, từng miền và tập unseen. Để chấm, đặt `MODE = "test"` và `TEST_CHECKPOINT` trỏ đến `best_macro_cer.pt` của bản CTC phụ. Tệp kết quả gồm `test_metrics.csv`, `test_metrics.json` và `test_predictions.csv`.

Nếu `smoke` báo CTC chỉ nhận ít dòng, kiểm tra chiều rộng input và nhãn Stage 1 trong log. Nếu gặp CUDA OOM, giảm `TRAIN_BATCH` hoặc `EVAL_BATCH` cho lượt mới. Nếu lỗi CUDA xuất hiện ở cell đầu, kiểm tra image GPU hỗ trợ Blackwell. [PyTorch và Blackwell](https://pytorch.org/blog/pytorch-2-7/)
