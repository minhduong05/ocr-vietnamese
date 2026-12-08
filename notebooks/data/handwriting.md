# Chuẩn bị dữ liệu chữ viết tay trên Colab

[Notebook chuẩn bị dữ liệu](prepare_handwriting_colab.ipynb) dùng để khám phá, làm sạch và gộp VietHTR-Line, UIT-HWDB-Line và InkData thành một bộ chữ viết tay dùng chung cho các model OCR. Cả train và test gốc đều tham gia vào lần chia train/validation mới.

## 1. Tải dữ liệu lên Drive

Mở [thư mục Drive của nhóm](https://drive.google.com/drive/folders/1niiF0KBVzZC7qm3MAbUub7TtWCz9HUr0?usp=sharing) bằng tài khoản sẽ dùng trên Colab. Nhóm đã có thư mục `handwriting_input` với ba tệp bên dưới. Khi tái lập trên Drive khác, đặt ba ZIP vào thư mục cùng tên.

| Tên tệp nguồn | Tên trên Drive | Nội dung |
|---|---|---|
| `viet_htr.zip` | `viet_htr.zip` | VietHTR-Line, định dạng Arrow |
| `UIT_HWDB_line.zip` | `UIT_HWDB_line.zip` | Ảnh dòng và nhãn JSON của UIT |
| `data_line.zip` | `data_line.zip` | Ảnh dòng InkData và hai file nhãn TSV |

Tải ZIP nguyên file. Notebook tự đọc nhãn từ các archive.

Nếu cần tạo lại `viet_htr.zip`, xin quyền truy cập VietHTR-Line trên Hugging Face, rồi đăng nhập bằng tài khoản đã được cấp quyền. Chạy từ thư mục gốc repo. [Nguồn VietHTR-Line](https://huggingface.co/datasets/5CD-AI/VietHTR-Line)

```bash
python -m pip install datasets huggingface_hub
hf auth login
python scripts/data/prepare_viethtr.py
```

Script tải hoặc dùng lại cache `VietHTR-line/`, rồi tạo `data/viet_htr.zip` với các shard Arrow trong `viet_htr/train/` và `viet_htr/test/`. Đặt `--cache-dir` hoặc `--output` để chọn vị trí khác. Để chạy lại đúng split dùng trong báo cáo, dùng gói gốc đã lưu dưới `handwriting_input/`.

## 2. Mở notebook và kết nối Drive

1. Dùng shortcut đã có tới **`Hoc_sau_project`** trong **My Drive**. Nếu thư mục nhóm đã nằm trong My Drive, dùng đường dẫn trực tiếp đến thư mục đó. [Cách tạo shortcut trên Drive](https://support.google.com/drive/answer/9700156)
2. Mở [Google Colab](https://colab.research.google.com/) rồi vào **File → Upload notebook** và chọn `prepare_handwriting_colab.ipynb`. Runtime CPU là đủ. Nên còn khoảng 8 GB đĩa trống trong runtime để giải nén và đóng gói cục bộ.
3. Chạy ô mount Drive bằng tài khoản có quyền tạo file trong thư mục nhóm. Giá trị mặc định của `DRIVE_DIR` là `/content/drive/MyDrive/Hoc_sau_project`. Nếu shortcut có tên hoặc vị trí khác, mở mục **Files** trong Colab, tìm shortcut dưới `drive` và dán đường dẫn của nó vào `DRIVE_DIR`. [Hướng dẫn kết nối Drive trên Colab](https://research.google.com/colaboratory/faq.html)
4. Chạy các ô theo thứ tự. Kiểm tra ảnh mẫu và nhãn gốc/nhãn sạch, số mẫu mỗi nguồn, phân bố độ dài nhãn và tỷ lệ rộng/cao, số mẫu bị loại và tỷ lệ train/val thực tế. Chạy ô cuối để tạo gói kết quả trong thư mục Drive của nhóm.

## 3. Cách làm sạch và chia tập

- Chuẩn hóa nhãn Unicode NFC và khoảng trắng. Giữ nguyên dấu tiếng Việt, hoa/thường, dấu câu và nhãn gốc để đối chiếu.
- Kiểm tra ảnh có đọc được và xoay đúng hướng EXIF. Giữ kích thước tự nhiên sau khi xoay và giữ ảnh màu hoặc xám theo nguồn. Các ảnh JPEG/PNG RGB hoặc L đã đúng hướng được giữ nguyên bytes. Ảnh cần chuyển mode, xử lý trong suốt hoặc xoay được lưu PNG.
- Phát hiện ảnh trùng chính xác bằng hash pixel sau khi chuẩn hóa hướng và màu. Giữ một bản nếu nhãn khớp và ghi các cụm có nhãn mâu thuẫn vào nhật ký. Các ảnh gần trùng do cắt, xoay hoặc nén khác nhau có thể cần rà thêm.
- Chia khoảng 90/10 theo từng nguồn với seed 2026. InkData dùng tiền tố tên tài liệu, UIT dùng thư mục ảnh và VietHTR dùng nhóm nhãn chuẩn hóa vì bản cục bộ thiếu ID trang hoặc người viết. Các nhóm nối qua ảnh trùng cũng đi cùng nhau. Đây là validation theo nhóm có thể xác định từ dữ liệu hiện có.

## 4. Dùng dữ liệu đã gộp

Mỗi lần xuất thành công sẽ tạo một thư mục riêng dưới `handwriting_output/<mã_lần_chạy>/` trong Drive của nhóm. Mở `split_summary.json` để xem nhanh thống kê và lấy `handwriting_train_val.zip` để dùng dữ liệu đã gộp.

| Thành phần trong ZIP | Dùng để làm gì |
|---|---|
| `images/` | Ảnh JPEG/PNG đã kiểm tra và chuẩn hóa hướng, phân theo nguồn |
| `train.jsonl`, `val.jsonl` | Đường dẫn ảnh, nguồn, split gốc, mã nhóm, nhãn gốc và nhãn sạch |
| `excluded.jsonl` | Mẫu bị loại, lý do và mã mẫu được giữ nếu có ảnh trùng |
| `source_profile_before_split.csv` | Thống kê kích thước, độ dài nhãn và số thay đổi theo nguồn trước khi loại trùng và chia tập |
| `character_frequency.csv` | Tần suất và mã Unicode của từng ký tự theo nguồn và split mới |
| `split_summary.json` | Số lượng theo nguồn, split, lý do loại và quy tắc chuẩn hóa |

Để đọc một mẫu, lấy đường dẫn `image` tương đối với thư mục giải nén và nhãn `text_clean`. Chọn resize, padding, augment và tokenizer hoặc bảng ký tự trong notebook huấn luyện của model bạn muốn dùng.
