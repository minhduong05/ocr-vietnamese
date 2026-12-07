"""Sync the standalone Colab notebooks with the modular OCR source.

Edit shared data/training cells in the C notebook and model code under src/.
Run `python -m scripts.build_transformer_notebooks` from the repository root.
"""

from copy import deepcopy
import hashlib
from pathlib import Path
import re

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
C_NAME = "Transformer MoE model C.ipynb"
B_NAME = "Transformer model B.ipynb"

MODEL_CELLS = {
    "line_cnn": ("src/models/crnn/model.py",),
    "language_transformer": ("src/models/transformer/model.py",),
    "moe_ffn": ("src/models/sparse_moe/router.py", "src/models/sparse_moe/model.py"),
}


def inline_source(path):
    # Dependencies between these modules are already defined in preceding cells.
    code = (ROOT / path).read_text(encoding="utf-8")
    code = re.sub(r"^from src\.models\..+\n", "", code, flags=re.MULTILINE)
    return f"# Source: {path}\n{code.rstrip()}"


def build():
    shared = nbformat.read(NOTEBOOKS / C_NAME, as_version=4)
    model_sources = {section: "\n\n".join(inline_source(p) for p in paths)
                     for section, paths in MODEL_CELLS.items()}
    model_hash = hashlib.sha256("\n".join(model_sources.values()).encode("utf-8")).hexdigest()
    for variant, name in (("C", C_NAME), ("B", B_NAME)):
        notebook = deepcopy(shared)
        notebook.cells[0].source = re.sub(r"^# .*", f"# Pipeline {variant} · " + (
            "CNN + Transformer + Sparse MoE" if variant == "C" else "CNN + Transformer dense"
        ), notebook.cells[0].source, count=1)
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            section = cell.metadata.get("model_module")
            if section:
                cell.source = model_sources[section]
                if section == "moe_ffn":
                    cell.source += f'\n\nMODEL_CODE_SHA256 = "{model_hash}"'
            elif cell.metadata.get("ocr_config"):
                cell.source = re.sub(r'^MODEL_KIND = "[BC]"$', f'MODEL_KIND = "{variant}"',
                                     cell.source, count=1, flags=re.MULTILINE)
            compile(cell.source, f"{name}:{cell.id}", "exec")
            cell.outputs = []
            cell.execution_count = None
        notebook.metadata.setdefault("colab", {})["name"] = name
        nbformat.validate(notebook)
        nbformat.write(notebook, NOTEBOOKS / name)
        print(f"Wrote {name}")


if __name__ == "__main__":
    build()
