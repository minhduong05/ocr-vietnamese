# Dữ liệu Stage 1 cho hai notebook MoE trên Kaggle

[Notebook tạo split Phase 1 trên Colab](prepare_stage1_printed_colab.ipynb)

Notebook ghi split tái tạo vào `DATA/stage1_split_runs/<lượt>/`. Dùng split chính thức trong `DATA/stage1_printed_splits/` để chạy lại bảng điểm và đối chiếu SHA-256.

## Chuẩn bị hai ZIP chạy Kaggle

1. Từ trình duyệt trên máy tính, mở **DATA → ocr_dataset.zip** rồi bấm **Download**. Giữ nguyên ZIP ảnh gốc. Kích thước tệp đã đối chiếu trên Drive là **7.706.859.350 byte**, khoảng **7,71 GB**. [Tải ZIP ảnh gốc](https://drive.google.com/file/d/1PTFSlEBqPHhA6gsAqDKoLX81GP0fMQVZ/view) · [Thư mục DATA](https://drive.google.com/drive/folders/15phi71lVMWaNjh33PhPZkQazUabvTCUq)
2. Chuẩn bị `stage1_printed_splits_kaggle.zip` từ thư mục split trên Drive theo hướng dẫn bên dưới.
3. Upload **hai ZIP riêng** ở bước tiếp theo. Giữ tên thư mục ảnh và đường dẫn tương đối bên trong các TSV. Các checkpoint cũ, `ocr_metadata.parquet`, `stage1_master_clean.parquet`, `rejected.parquet` và `val_small.txt` nằm ngoài danh sách tệp cần cho notebook này.

Nếu tự làm ZIP split, tải thư mục `DATA/stage1_printed_splits` từ Drive. Giải nén lớp bọc do Drive tạo khi tải thư mục. Trong `stage1_printed_splits/`, giữ các tệp sau rồi nén **thư mục** đó thành `stage1_printed_splits_kaggle.zip`. Trên Windows có thể chạy lệnh dưới đây trong thư mục cha. [Thư mục split gốc](https://drive.google.com/drive/folders/1IYJ1ef2BfQrCxWAmHuuDh5PEwANsvpA2)

| Nhóm | Tệp phải có |
| --- | --- |
| Cấu hình | `data_card.json`, `vocab_stage1.json` |
| Train | `train.txt` |
| Validation | `val.txt`, `val_vi.txt`, `val_en.txt`, `val_meta.txt`, `val_random.txt` |
| Test Stage 1 | `test_all_printed.txt`, `test_unseen.txt`, `test_vi.txt`, `test_en.txt`, `test_meta.txt`, `test_random.txt` |

```powershell
Compress-Archive -LiteralPath .\stage1_printed_splits -DestinationPath .\stage1_printed_splits_kaggle.zip
```


Xem hướng dẫn chạy notebook cho [Auxiliary CTC](../train/phase1/auxiliary_ctc.md) và [Position Attention](../train/phase1/position_attention.md).
