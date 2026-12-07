# Full fine-tuning CRNN trên chữ viết tay

Mở [notebook CRNN Full](01_full_crnn_colab.ipynb) trong Colab, chọn GPU A100 và chạy các ô theo thứ tự. Mount Drive bằng tài khoản có quyền ghi vào `Hoc_sau_project`. [Thư mục dự án](https://drive.google.com/drive/folders/1niiF0KBVzZC7qm3MAbUub7TtWCz9HUr0?usp=sharing)

| Đầu vào dưới `Hoc_sau_project/` | Mục đích |
| --- | --- |
| `DATA/checkpoints_model1_crnn/crnn_best_macro_cer.pt` | Checkpoint Phase 1, epoch 15 |
| `handwriting_output/20261204_103903Z_6aa8a29d/handwriting_train_val.zip` | Dữ liệu train và validation chữ viết tay |
| `DATA/stage1_printed_splits/val_{vi,en,meta,random}.txt` và `DATA/ocr_dataset.zip` | Validation chữ in, được chấm khi có đủ tệp với `PRINTED_VAL = "auto"` |

Notebook huấn luyện CNN, BiLSTM và lớp đầu ra. Vocab giữ ID của ký tự cũ và thêm ký tự từ tập train chữ viết tay. Các dòng thiếu bước căn chỉnh CTC được lọc khỏi train. Checkpoint tốt nhất được chọn theo macro CER validation chữ viết tay. Mặc định train ít nhất 15 epoch và dừng sau 5 epoch liên tiếp không cải thiện.

Mỗi lượt lưu vào `crnn_handwriting_runs/full/<mã_lượt_chạy>/`. Giữ `RESUME_DIR = None` khi chạy mới. Khi tiếp tục, trỏ `RESUME_DIR` tới thư mục chứa `last.pt`. Notebook dùng lịch sử đã lưu để tính tiếp early stopping.

| Tệp | Nội dung |
| --- | --- |
| `baseline.json` | Kết quả của checkpoint Phase 1 trên validation |
| `last.pt`, `history.json` | Trạng thái huấn luyện gần nhất và lịch sử theo epoch |
| `best_merged.pt` | Trọng số và vocab của checkpoint tốt nhất để suy luận |
| `result.json` | Kết quả của checkpoint tốt nhất trên validation |
