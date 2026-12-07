"""Build the standalone, offline Pipeline B notebook."""

import argparse
import hashlib
from pathlib import Path

import nbformat as nbf

import re


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def inline_source(path):
    code = (ROOT / path).read_text(encoding="utf-8")
    code = re.sub(r"^from src\.models\..+\n", "", code, flags=re.MULTILINE)
    return f"# Source: {path}\n{code.rstrip()}"


SOURCE = Path(__file__).resolve().parent / "vietocr_kaggle_cells"
OUTPUT = NOTEBOOKS / "train" / "phase1" / "Pipeline B - VietOCR - Kaggle Offline.ipynb"
LEGACY_CODE_SHA256 = {
    "baseline": "32405e17ce92a638ff3f9f39a1699a37144f250a672a5966e05f3c982ae1f935",
    "position_attention": "8148458f3f2a5d6e9b68fcd617a702af6dbccbd8c45439abc4e2044fe04c3809",
    "aux_ctc": "e477ad933ccda2a124534d1b81846384fda2fe04c7d0f72b35dad1252039d933",
}
VARIANTS = {
    "baseline": (OUTPUT, "VietOCR MoE", "vietocr_b_moe_gray64_ema", ""),
    "position_attention": (
        NOTEBOOKS / "train" / "phase1" / "Pipeline B - Position Attention - Kaggle Offline.ipynb",
        "VietOCR MoE + Position Attention", "vietocr_b_moe_position_attention",
        """### Nhánh vị trí ở decoder lớp 6

Query ngữ cảnh lấy từ trạng thái decoder. Query vị trí chỉ lấy từ sinusoidal
embedding của bước sinh chữ. Hai query cùng đọc các cột ảnh hợp lệ qua một bộ
key/value, rồi một cổng học được trộn hai kết quả trước FFN MoE. Suy luận tiếp tục
greedy và dùng chung cache key/value ảnh. Đây là bản điều chỉnh cho VietOCR từ
ý tưởng nhánh vị trí của [RobustScanner](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123640137.pdf).
""",
    ),
    "aux_ctc": (
        NOTEBOOKS / "train" / "phase1" / "Pipeline B - Auxiliary CTC - Kaggle Offline.ipynb",
        "VietOCR MoE + CTC phụ", "vietocr_b_moe_aux_ctc",
        """### CTC phụ trên encoder

Đầu CTC chiếu mỗi cột đặc trưng encoder sang vocab CTC của Stage 1.
Khi train, cộng `0.2 × CTC loss` vào loss decoder và router. Các nhãn CTC
bỏ EOS/PAD. Số frame hợp lệ lấy từ chiều rộng ảnh thật sau stride 4.
Dòng có ký tự lặp liền nhau cần thêm bước blank để căn chỉnh. Dòng thiếu
số frame chỉ được tính vào loss decoder. `history.json` và `history.csv`
ghi CTC loss và số dòng hợp lệ. Chấm CER/WER/Exact Match bằng greedy của decoder.
Tham khảo [kiến trúc kết hợp CTC–Attention cho OCR dòng chữ](https://link.springer.com/article/10.1007/s44443-026-00970-6).
""",
    ),
}


def build(variant="baseline"):
    output, title, run_dir, design = VARIANTS[variant]
    model = inline_source("src/models/transformer/vietocr.py")
    setup = (SOURCE / "setup.py").read_text(encoding="utf-8")
    setup = setup.replace('EXPERIMENT = "baseline"', f'EXPERIMENT = "{variant}"', 1)
    if variant == "position_attention":
        launch = """Gắn **OCR Stage 1**, chọn **RTX PRO 6000 96 GB** và đặt **Internet Off**.
Nếu train lại từ đầu, có thể import file này vào notebook Kaggle hiện tại và để
`RESUME_DIR = None`. Để chạy tiếp, gắn Output của phiên cũ qua **Add Input** và
trỏ `RESUME_DIR` đến thư mục chứa `last.pt`. Hướng dẫn đầy đủ nằm trong
`position_attention.md` đi kèm file này.
`check` dùng khi cần kiểm tra lại input, còn `smoke` thử vài batch trên GPU. Đặt
`MODE = "train"` rồi chọn **Save Version → Save & Run All** để train chính thức."""
    else:
        launch = """Gắn Kaggle Dataset Stage 1 đã upload từ ngoài notebook nếu thể lệ cho phép.
Đặt **Internet Off**. Chạy `check` với CPU kiểm tra input, rồi chọn
**RTX PRO 6000 96 GB** cho `smoke` và `train`. Lượt train chính chạy qua **Save & Run All**."""
    cells = [
        nbf.v4.new_markdown_cell(f"""# Pipeline B · {title} trên Kaggle offline

Notebook train **VGG19-BN + Transformer MoE** từ đầu trên Stage 1. Kiến trúc dựa trên
`vgg_transformer`, cấu hình VietOCR công bố **88,00% đúng nguyên dòng** trên benchmark của họ.
Xem [bảng kết quả gốc](https://github.com/pbcquoc/vietocr/blob/fe8c3a7fc714aec57ab81cec844eb3adf0c1636c/README.md#L41-L48).

{launch}

Thư mục output mặc định là `/kaggle/working/{run_dir}`. Toàn bộ mã chạy nằm trong notebook.
"""),
        nbf.v4.new_code_cell(setup),
        nbf.v4.new_markdown_cell("""## 1. Dữ liệu Stage 1

Dữ liệu có thể là archive gốc hoặc cây ảnh đã giải nén. Các tệp TSV giữ nguyên
đường dẫn và nhãn. Ảnh chuyển sang xám `L`, resize bilinear về cao 64 px, giới hạn
chiều rộng ở 2240 px khi train và 3200 px khi đánh giá. Batch đệm trắng tới bội số 4
rồi chuẩn hóa với mean và std đều bằng 0,5. Phép resize giữ chiều rộng tự nhiên
trong giới hạn cấu hình, còn bước đệm xử lý căn bội số 4."""),
        nbf.v4.new_code_cell((SOURCE / "data.py").read_text(encoding="utf-8")),
        nbf.v4.new_markdown_cell("""## 2. VGG19-BN và Transformer MoE

CNN nhận một kênh và dùng bốn bước average pooling, giảm độ cao 16 lần và chiều
rộng 4 lần. CNN lấy trung bình đặc trưng theo trục cao để đưa một token trên mỗi
cột vào Transformer. Cả 6 lớp encoder và 6 lớp decoder đều dùng FFN MoE.
Mỗi lớp có router riêng chọn Top-1 trong 3 expert `256 → 2048 → 256` cho từng token hợp lệ.
Mỗi lớp decoder giữ bộ expert của riêng lớp đó trong cả train và sinh chữ.
Attention có KV cache để sinh tuần tự.""" + ("\n\n" + design.strip() if design else "")),
        nbf.v4.new_code_cell(model),
        nbf.v4.new_markdown_cell("""## 3. Huấn luyện, đánh giá và lưu checkpoint

Mỗi epoch hoàn chỉnh đi qua toàn bộ split train. `MAX_EPOCHS=None` để thời gian
và Macro-CER quyết định số epoch. Validation dùng trọng số EMA và giải mã greedy
trên cùng một mẫu cố định từ bốn miền. Gần hết thời gian, notebook chừa thời gian
để chấm trọng số đang có, kể cả khi epoch cuối còn dang dở. Scheduler và early
stopping đếm theo các epoch hoàn chỉnh.

Loss gồm cross-entropy, 0,01 lần loss cân bằng tải và 0,001 lần router z-loss.
`history.json` ghi từng loss và số token của từng expert. `last.pt` lưu trọng số
train, EMA và vị trí batch để tiếp tục khi một epoch bị ngắt.""" + ("""

Position Attention tích lũy phép nhân ma trận BF16 ở FP32. Nếu loss hoặc chuẩn
gradient có NaN/Inf, notebook khôi phục trạng thái trước batch và thử lại bằng FP32.
Batch còn lỗi được bỏ qua, tối đa ba batch trong một epoch. Lỗi tiếp theo lưu
`last.pt` và kết thúc phiên với `reason = "nonfinite_batch_limit"`.
Notebook lưu định kỳ mỗi 15 phút và ghi tiến độ vào log mỗi 250 batch."""
            if variant == "position_attention" else "")),
        nbf.v4.new_code_cell((SOURCE / "training.py").read_text(encoding="utf-8")),
        nbf.v4.new_markdown_cell("""## 4. Chạy chế độ đã chọn

`check` kiểm tra đường dẫn các split, ảnh, vocab và tensor mẫu trên CPU.
`smoke` đo thử vài bước BF16 và greedy.
`train` lưu kết quả vào output với khoảng đệm trước mốc 9 giờ.
`test` nạp best checkpoint và chấm đầy đủ test Stage 1 trong một lượt đọc ảnh."""),
    ]
    run_source = (f"LEGACY_CODE_SHA256 = {LEGACY_CODE_SHA256[variant]!r}\n\n"
                  + (SOURCE / "run.py").read_text(encoding="utf-8"))
    code_sources = [cell.source for cell in cells if cell.cell_type == "code"]
    digest = hashlib.sha256("\n".join([*code_sources, run_source]).encode("utf-8")).hexdigest()
    cells.append(nbf.v4.new_code_cell(f"CODE_SHA256 = {digest!r}\n\n{run_source}"))
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "accelerator": "GPU",
    })
    for index, cell in enumerate(cells):
        if cell.cell_type == "code":
            compile(cell.source, f"{output.name}:cell{index}", "exec")
    nbf.validate(notebook)
    nbf.write(notebook, output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", metavar="VARIANT", default=["aux_ctc", "position_attention"])
    args = parser.parse_args()
    for variant in args.variants:
        if variant not in VARIANTS:
            parser.error("Variants: " + ", ".join(VARIANTS))
        build(variant)
