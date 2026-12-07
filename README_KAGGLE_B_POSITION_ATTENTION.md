# Pipeline B · Position Attention trên Kaggle Offline

Dùng [notebook Position Attention](notebooks/Pipeline%20B%20-%20Position%20Attention%20-%20Kaggle%20Offline.ipynb). Notebook độc lập, mặc định train toàn bộ Pipeline B từ đầu.

## Chạy lại trên Kaggle sau lỗi gradient

1. Mở **Output** của đúng phiên Position Attention đã lỗi và tìm `vietocr_b_moe_position_attention/last.pt`.
   - **Output thiếu `last.pt`**. Dùng lại notebook Position Attention hiện tại. Bấm **Edit → File → Import Notebook** và chọn file `.ipynb` mới. Trong cell đầu, để `MODE = "train"` và `RESUME_DIR = None`. Lượt chạy mới bắt đầu từ epoch 1. [Kaggle về nhập notebook vào bản đang chỉnh sửa](https://www.kaggle.com/product-feedback/56142)
   - **Output có `last.pt`**. Nếu muốn tiếp tục từ đó, cách dễ nhất là tạo một notebook chạy tiếp, import file `.ipynb` mới, rồi vào **Add Input → Notebook Output Files** để gắn output của phiên cũ. Đặt `RESUME_DIR` theo phần [Chạy tiếp từ checkpoint](#chạy-tiếp-từ-checkpoint). [Tài liệu Kaggle về gắn output](https://www.kaggle.com/docs/notebooks#adding-data-sources)
2. Kiểm tra **Input** vẫn có dataset **OCR Stage 1** (`minhmit146/ocr-stage-1`). Nếu cần gắn lại, dùng **Add Input → Datasets** và chọn dataset đã upload. Kaggle có thể cần thời gian để gắn và đọc input khi mở phiên mới.
3. Trong **Session options**, chọn **GPU RTX PRO 6000** và **Internet Off**. Giữ `EXPERIMENT = "position_attention"`. Có thể bỏ qua `check` nếu vẫn dùng dataset Stage 1 đã xác nhận trước đó. Có thể chạy `smoke` một lần trong phiên tương tác để thử GPU với bản mới, rồi đổi lại `MODE = "train"`.
4. Chọn **Save Version → Save & Run All** để chạy train trong một phiên riêng. Tên phiên gợi ý là `B Position Attention - Stage 1 - Gradient Fix`. [Tài liệu Kaggle về phiên chạy](https://www.kaggle.com/docs/notebooks#notebook-versions-and-containers)
5. Trong **Logs**, tìm dòng `Position Attention | BF16 với tích lũy GEMM FP32` và các dòng `Epoch ... | batch ...`. Nếu tiếp tục từ checkpoint, cần thấy thêm `Tiếp tục epoch ...`. Nếu train lại từ đầu, log sẽ ghi `Khởi tạo toàn bộ VGG, Transformer và các expert từ đầu.`

## Thiết kế

VGG19-BN nhận ảnh xám cao 64 px. Encoder có 6 lớp và decoder có 6 lớp. Cả 12 FFN dùng MoE với 3 expert riêng mỗi lớp, định tuyến Top-1. Tiền xử lý Stage 1 giữ resize bilinear, giới hạn rộng 2240/3200 px, đệm trắng đến bội số 4 và chuẩn hóa 0,5/0,5.

Trong **decoder lớp 6**, cross-attention có hai query. Query ngữ cảnh lấy từ trạng thái decoder. Query vị trí lấy từ sinusoidal embedding ở bước sinh hiện tại. Hai query đọc chung K/V ảnh, loại vùng đệm. Cổng học được trộn hai kết quả rồi đưa vào FFN MoE của lớp. Cùng một module được gọi khi train cả chuỗi và khi giải mã từng ký tự bằng KV cache. Cổng khởi tạo ưu tiên ngữ cảnh, sau đó học mức đóng góp của tín hiệu vị trí. [RobustScanner, ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123640137.pdf)

## Chuẩn bị và gắn dữ liệu

1. Trên máy, tải `ocr_dataset.zip` (7,71 GB) và lấy `stage1_printed_splits_kaggle.zip` (18,3 MB). Vào **Kaggle → Datasets → New Dataset**, upload hai ZIP riêng và đợi Kaggle xử lý. Một Dataset Stage 1 dùng được cho cả Position Attention và Auxiliary CTC. [ZIP ảnh gốc](https://drive.google.com/file/d/1PTFSlEBqPHhA6gsAqDKoLX81GP0fMQVZ/view) · [Cấu trúc dữ liệu Stage 1](README_KAGGLE_PIPELINE_B.md#2-chuẩn-bị-hai-zip-trên-máy-tính)
2. Mở Kaggle Notebook trong phiên bạn có quyền dùng RTX PRO 6000. Với [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent), xem **Rules / Code Requirements** và **Session options** trong tài khoản của bạn. Quyền dùng GPU, input và thời lượng phiên phụ thuộc cấu hình được cấp. Notebook này tạo checkpoint OCR. [Kaggle Code Competitions](https://www.kaggle.com/docs/competitions)
3. Trong trình soạn notebook, mở **File → Import Notebook** và chọn file Position Attention đã tải. Mở **Input → Add Input → Datasets**, chọn Dataset Stage 1, rồi đặt **Internet Off** trong **Session options**. Các cell đọc từ `/kaggle/input`.
4. Giữ `SPLIT_DIR = None` và `IMAGE_SOURCE = None` để tự dò. Khi có nhiều input, dùng **Copy path** để điền hai đường dẫn trong cell đầu. `SPLIT_DIR` là thư mục chứa `train.txt` và `vocab_stage1.json`. `IMAGE_SOURCE` là tệp `ocr_dataset.zip` hoặc thư mục chứa trực tiếp `vi_00`, `vi_01`, `en_00`, `en_01`, `meta` và `random`.

## Chạy phiên đầu

| Bước | Thao tác | Log cần thấy |
| --- | --- | --- |
| Kiểm tra dữ liệu lần đầu | Đặt `MODE = "check"`, chọn CPU nếu có, rồi chạy tất cả cell | `Kiểm tra OK` và **536.307** đường dẫn ảnh được đối chiếu |
| Thử GPU tùy chọn | Chọn **RTX PRO 6000 96 GB**, giữ Internet Off, đặt `MODE = "smoke"` rồi chạy lại tất cả cell | Tên GPU, CUDA/BF16, loss vài batch, `Greedy OK ... cache 342 bước` và peak VRAM |
| Train chính | Đặt `MODE = "train"`, lần đầu để `RESUME_DIR = None`, chọn **Save Version → Save & Run All** | Epoch, Macro-CER EMA, best step, LR và thời gian |

`EXPERIMENT` đã đặt là `"position_attention"`. Output mặc định nằm ở `/kaggle/working/vietocr_b_moe_position_attention/`. Phiên **Save & Run All** chạy từ trạng thái sạch với input đã gắn. [Tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks#notebook-versions-and-containers)

`smoke` khởi tạo model để thử tối đa 3 batch train, rồi chạy greedy trên một batch validation theo `EVAL_BATCH`. Nó cấp phát cache 342 bước và sinh tối đa 16 bước để kiểm tra đường giải mã và bộ nhớ. Lượt này kiểm tra các bước chạy ban đầu. Lượt `train` mới nạp `RESUME_DIR` và đi qua toàn bộ tập train. Sau khi thấy `Greedy OK`, đổi `MODE` về `"train"` trước khi bấm **Save & Run All**.

Cấu hình khởi đầu dùng batch train 96, BF16, AdamW, warmup tối đa 500 bước lên LR `3e-4`, EMA và loss cân bằng tải MoE. Mẫu validation cố định lấy tối đa 1.536 dòng mỗi miền, tổng 5.428 dòng trong Stage 1.

## Xử lý lỗi gradient NaN hoặc Inf

- Log ghi tiến độ từ batch đầu tiên, rồi mỗi 250 batch. Dòng `Thử lại FP32 thành công` cho biết optimizer đã có thể cập nhật sau lượt thử lại.
- Nếu loss hoặc chuẩn gradient có `NaN` hay `Inf`, notebook khôi phục bộ đệm BatchNorm, bộ đếm router và trạng thái ngẫu nhiên rồi thử lại cùng batch bằng FP32. Optimizer và EMA cập nhật khi lượt thử có loss và gradient hữu hạn. Nếu lượt thử vẫn lỗi hoặc FP32 hết VRAM, notebook ghi lại và bỏ tối đa 3 batch trong một epoch. Khi gặp batch lỗi thứ tư, phiên lưu `last.pt` và kết thúc với mã `nonfinite_batch_limit` trong `run_summary.json`.
- Nếu gặp `nonfinite_batch_limit`, lưu `last.pt` và log các dòng `Batch lỗi số học`. Checkpoint đang trỏ đến batch gây dừng và giữ bộ đếm lỗi của epoch đó.

## Epoch, lưu trạng thái và chạy tiếp

- `MAX_EPOCHS = None`. Một epoch đầy đủ đi qua 426.167 dòng train. Sau **2 epoch đầy đủ** chững, scheduler có thể giảm LR một nửa. Early stopping mặc định là **5 epoch đầy đủ liên tiếp** mà Macro-CER không giảm hơn **0,03 điểm phần trăm**. Nếu chọn kiên nhẫn hơn, đặt `EARLY_PATIENCE = 10` trước lượt train đầu tiên và giữ giá trị đó khi chạy tiếp.
- `SESSION_HOURS = 9` và `FINAL_BUFFER_MINUTES = 20` đặt mốc làm việc ở **8 giờ 40 phút** tính từ cell đầu. Notebook chừa thời gian chấm validation, kể cả khi epoch cuối còn dang dở. Mốc giữa epoch có thể thành best nếu CER thấp hơn.
- `last.pt` ghi khoảng mỗi 15 phút và sau validation. Tệp chứa model, EMA, optimizer, scheduler, RNG, vị trí batch, bộ đếm router và tiến độ dừng sớm. `best_macro_cer.pt` chứa EMA đạt Macro-CER thấp nhất. `history.csv`, `history.json` và `run_summary.json` cho biết best step, phần trăm epoch, số batch bỏ và lý do dừng.

### Chạy tiếp từ checkpoint

Trong **Add Input → Notebook Output Files**, chọn notebook nguồn của Position Attention. Gắn **cả `last.pt` và `best_macro_cer.pt`** từ cùng phiên nếu phiên đó đã có best. Nếu phiên chưa kịp chấm validation, `last.pt` đủ để tiếp tục. Dùng **Copy path** ở input để lấy đường dẫn thật, rồi điền **thư mục chứa** `last.pt` trong cell đầu.

```python
MODE = "train"
RESUME_DIR = Path("/kaggle/input/notebooks/<tai-khoan>/<notebook-nguon>/vietocr_b_moe_position_attention")
```

Giữ cùng dataset Stage 1 và cấu hình train của checkpoint. Bản sửa nhận checkpoint từ bản Position Attention cũ nếu cấu hình và SHA-256 của split khớp. Log `Tiếp tục epoch ...` phải khớp `next_epoch` và `next_batch` nếu phiên trước có `run_summary.json`. Nếu đã đến early stopping, trạng thái tiếp tục sẽ giữ kết luận đó.

Kiểm tra trạng thái phiên và tab **Output** trước khi bắt đầu lượt tiếp theo. Nếu runtime bị cắt đột ngột, khả năng tiếp tục phụ thuộc vào checkpoint hiện có trong một phiên bản output đã lưu.

## Đọc kết quả

Chọn best theo **Macro-CER validation trên bốn miền vi/en/meta/random**, dùng EMA và greedy có KV cache. Các metric vẫn là **CER, WER, Exact Match và số dòng thiếu EOS**. Chế độ `test` chấm toàn bộ test Stage 1 và tập unseen. Đặt `TEST_CHECKPOINT` đến `best_macro_cer.pt` của bản Position Attention trước khi chạy `MODE = "test"`. Các tệp xuất gồm `test_metrics.csv`, `test_metrics.json` và `test_predictions.csv`.

Nếu báo lỗi input, chạy lại `check` với đường dẫn **Copy path**. Nếu CUDA báo hết bộ nhớ trong lượt `smoke`, giảm `TRAIN_BATCH` hoặc `EVAL_BATCH` trong lượt mới. Nếu lỗi CUDA xuất hiện ngay ở cell đầu, kiểm tra image GPU hỗ trợ Blackwell. [PyTorch và Blackwell](https://pytorch.org/blog/pytorch-2-7/)
