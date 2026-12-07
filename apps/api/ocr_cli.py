"""Chạy OCR từ dòng lệnh, không cần web.

Ví dụ (trong thư mục apps/api):
    python ocr_cli.py --list
    python ocr_cli.py anh.png
    python ocr_cli.py anh.png --model transformer --mode handwritten
    python ocr_cli.py anh.png --json > ket_qua.json
"""

import argparse
import json
import sys

from PIL import Image, ImageOps

from ocr_service.registry import MODES, SPECS, ModelUnavailable, Registry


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
        print(f"Thư mục checkpoint: {registry.root}\nThiết bị: {registry.device}\n")
        for model in registry.status():
            for mode, entry in model["modes"].items():
                mark = "OK   " if entry["available"] else "THIẾU"
                detail = entry.get("path") or entry.get("expected_path") or entry.get("reason")
                print(f"[{mark}] {model['id']:<24} {mode:<12} {detail}")
                if not entry["available"] and entry.get("drive_source"):
                    print(f"        tải từ Drive: {entry['drive_source']}")
        return

    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    try:
        result = registry.run(image, args.model, args.mode)
    except ModelUnavailable as exc:
        sys.exit(f"Lỗi: {exc}")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    for i, line in enumerate(result["lines"], 1):
        print(f"{i:>3}. [{line['confidence']:.0%}] {line['text']}")
    t = result["timing"]
    print(f"\n{len(result['lines'])} dòng | tách dòng {t['detection_ms']} ms | nhận dạng {t['recognition_ms']} ms "
          f"| {result['device']}")


if __name__ == "__main__":
    main()
