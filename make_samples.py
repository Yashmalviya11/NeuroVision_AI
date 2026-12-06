"""
Copy a few test images into samples/ so the app can offer one-click demo scans.

    python make_samples.py                       (uses dataset/test, 2 images per class)
    python make_samples.py --src "dataset/test" --per-class 3
"""
import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="dataset/test")
    parser.add_argument("--dst", default="samples")
    parser.add_argument("--per-class", type=int, default=2)
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if not src.exists():
        raise SystemExit(f"Folder not found: {src}  (use --src to point to your test folder)")
    dst.mkdir(exist_ok=True)

    rng = random.Random(42)
    total = 0
    for class_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            continue
        for i, f in enumerate(rng.sample(files, min(args.per_class, len(files))), start=1):
            target = dst / f"{class_dir.name}_{i}{f.suffix.lower()}"
            shutil.copy(f, target)
            total += 1
            print("copied", target)
    print(f"\nDone: {total} sample images in {dst}/")


if __name__ == "__main__":
    main()
