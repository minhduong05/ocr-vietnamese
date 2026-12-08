"""Download VietHTR-Line and package it for the handwriting preparation notebook."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ID = "5CD-AI/VietHTR-Line"


def prepare(cache_dir: Path, output: Path) -> None:
    from datasets import DatasetDict, load_dataset

    source = load_dataset(DATASET_ID, cache_dir=str(cache_dir), token=True)
    dataset = DatasetDict({split: source[split] for split in ("train", "test")})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging_dir:
        staging = Path(staging_dir)
        dataset.save_to_disk(str(staging / "viet_htr"))
        archive = Path(shutil.make_archive(
            str(staging / "viet_htr"), "zip", root_dir=staging, base_dir="viet_htr"
        ))
        archive.replace(output)

    print(f"Đã đóng gói {len(dataset['train']):,} dòng train và {len(dataset['test']):,} dòng test.")
    print(output.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "VietHTR-line")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "viet_htr.zip")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("--output must end with .zip")
    prepare(args.cache_dir, args.output)


if __name__ == "__main__":
    main()
