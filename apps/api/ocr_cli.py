"""Chạy OCR từ dòng lệnh, không cần web.

Ví dụ (từ gốc repo hoặc trong apps/api):
    python apps/api/ocr_cli.py --list
    python apps/api/ocr_cli.py apps/web/public/samples/truyen-kieu.png
    python apps/api/ocr_cli.py anh.png --model transformer --mode handwritten
    python apps/api/ocr_cli.py anh.png --json > ket_qua.json
"""

import argparse
import json
import sys
from pathlib import Path

API_DIR = Path(__file__).resolve().parent
REPO_ROOT = API_DIR.parents[1]
for _path in (str(REPO_ROOT), str(API_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from ocr_service.registry import DetectorUnavailable, MODES, ModelUnavailable, Registry, SPECS
from src.pipeline.detector import open_page


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # In tiếng Việt đúng trên PowerShell/cmd.
    parser = argparse.ArgumentParser(description="Nhận dạng văn bản tiếng Việt trong ảnh.")
    parser.add_argument("image", nargs="?", help="Ảnh đoạn văn hoặc ảnh một dòng")
    parser.add_argument("--model", default="crnn", choices=list(SPECS))
    parser.add_argument("--mode", default="printed", choices=MODES, help="printed: chữ in, handwritten: viết tay")
    parser.add_argument("--json", action="store_true", help="In toàn bộ kết quả dạng JSON")
    parser.add_argument("--list", action="store_true", help="Liệt kê checkpoint đã có/còn thiếu")
    args = parser.parse_args()

    registry = Registry()
    if args.list or not args.image:
        print(f"Thư mục checkpoint: {registry.root}\nThiết bị: {registry.device}\nDetector: {registry.detector_name}\n")
        for model in registry.status():
            for mode, entry in model["modes"].items():
                mark = "OK   " if entry["available"] else "THIẾU"
                detail = entry.get("path") or entry.get("expected_path") or entry.get("reason")
                print(f"[{mark}] {model['id']:<24} {mode:<12} {detail}")
                if not entry["available"] and entry.get("drive_source"):
                    print(f"        tải từ Drive: {entry['drive_source']}")
        return

    with open(args.image, "rb") as stream:
        image = open_page(stream)
    try:
        result = registry.run(image, args.model, args.mode)
    except (ModelUnavailable, DetectorUnavailable) as exc:
        sys.exit(f"Lỗi: {exc}")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    for i, line in enumerate(result["lines"], 1):
        print(f"{i:>3}. [{line['confidence']:.0%}] {line['text']}")
    t = result["timing"]
    print(
        f"\n{len(result['lines'])} dòng | tách dòng {t['detection_ms']} ms ({result['detector']}) "
        f"| nhận dạng {t['recognition_ms']} ms | {result['device']}"
    )


if __name__ == "__main__":
    main()
