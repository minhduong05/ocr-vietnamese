"""Install the four inference checkpoints from Drive or a mounted Drive folder."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(entry: dict, drive_root: Path | None) -> None:
    destination = ROOT / entry["api"]["local_path"]
    expected = entry["sha256"]
    if destination.is_file() and sha256(destination) == expected:
        print(f"OK  {destination.relative_to(ROOT)}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if drive_root is None:
            try:
                import gdown
                from gdown.exceptions import FileURLRetrievalError
            except ImportError as exc:
                raise RuntimeError("Install gdown with: python -m pip install gdown") from exc
            try:
                downloaded = gdown.download(id=entry["drive_id"], output=str(temporary))
            except FileURLRetrievalError as exc:
                raise RuntimeError(f"Drive download failed. Try --drive-root or download {entry['drive_path']} manually.") from exc
            if downloaded is None:
                raise RuntimeError(f"Drive download failed. Try --drive-root or download {entry['drive_path']} manually.")
        else:
            shutil.copyfile(drive_root / entry["drive_path"], temporary)
        actual = sha256(temporary)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {entry['drive_path']}: {actual}")
        temporary.replace(destination)
        print(f"OK  {destination.relative_to(ROOT)}")
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, help="Local path to the shared Hoc_sau_project folder")
    args = parser.parse_args()
    registry = json.loads((ROOT / "configs" / "ocr_checkpoints.json").read_text(encoding="utf-8"))
    any_failed = False
    for entry in registry:
        try:
            install(entry, args.drive_root)
        except (OSError, RuntimeError, ValueError) as exc:
            any_failed = True
            print(f"ERROR  {entry['api']['id']}: {exc}")
    if any_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
