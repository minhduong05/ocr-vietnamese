# Notebook đã chạy · Phase 1

Các bản xuất từ Kaggle giữ mã nguồn của phiên chạy và log dạng văn bản. Log ghi quá trình huấn luyện, macro CER validation và mốc chọn checkpoint.

| Model | Phiên train từ đầu | Phiên chạy tiếp | Checkpoint đưa vào đánh giá |
| --- | --- | --- | --- |
| MoE + Auxiliary CTC | [Log train](01_aux_ctc_train.ipynb) | [Log resume](02_aux_ctc_resume.ipynb) | Epoch 13, bước 57.720, macro CER validation 7,1662% |
| MoE + Position Attention | [Log train](03_position_attention_train.ipynb) | [Log resume](04_position_attention_resume.ipynb) | Epoch 19, bước 84.360, macro CER validation 8,7516% |

Đối chiếu các mốc trên với [checkpoint và SHA-256](../../../../reports/phase1/checkpoints.json). Xem [Stage 1 test](../../../../reports/phase1/stage1/comparison_test.csv) và [External 25k test](../../../../reports/phase1/external_25k/comparison_test.csv) để lấy điểm test.
