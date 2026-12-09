"""Suy luận OCR cho web demo: tách dòng trên ảnh đoạn văn rồi nhận dạng từng dòng.

Model và cách tiền xử lý lấy đúng theo notebook "Test 4 OCR Models" (Phase 1)
và hai notebook full fine-tuning chữ viết tay (Phase 2).
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    # Cho phép `import src.models...` khi chạy từ apps/api.
    sys.path.insert(0, str(REPO_ROOT))
