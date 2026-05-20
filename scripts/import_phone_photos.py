"""
Phone Photo Importer
=====================
Renames and organizes photos transferred from your phone into
class-specific folders, ready for annotation.

Usage:
    1. Transfer phone photos to a single folder (e.g. phone_dump/)
    2. Name each photo starting with the class:
           bottle_cup_001.jpg
           food_snack_012.jpg
           keys_wallet_003.jpg
       OR put them in subfolders named after each class.
    3. Run this script to organize + rename them uniformly.

    python scripts/import_phone_photos.py --input phone_dump/ --output dataset/raw_images
"""

import shutil
import argparse
from pathlib import Path

CLASSES = [
    "stationery",
    "phone_electronics",
    "eyewear",
    "drinkware",
    "footwear",
    "watch",
    "cutting_tools",
    "purse",
    "keys",
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp"}


def organize_by_prefix(input_dir: Path, output_dir: Path):
    """
    If images are all in one folder named like 'bottle_cup_001.jpg',
    sort them into subfolders by class prefix.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    unmatched = []

    for f in sorted(input_dir.iterdir()):
        if f.suffix.lower() not in IMG_EXTS:
            continue
        matched = False
        for cls in CLASSES:
            if f.stem.lower().startswith(cls):
                dest_dir = output_dir / cls
                dest_dir.mkdir(exist_ok=True)
                shutil.copy2(f, dest_dir / f.name)
                matched = True
                break
        if not matched:
            unmatched.append(f.name)

    if unmatched:
        print(f"\n[WARN] {len(unmatched)} files didn't match any class prefix:")
        for name in unmatched[:10]:
            print(f"       {name}")
        print("       Rename them manually to start with the class name.")


def organize_from_subfolders(input_dir: Path, output_dir: Path):
    """
    If images are already in subfolders named by class,
    flatten + rename them with a consistent naming scheme.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {cls: 0 for cls in CLASSES}

    for cls in CLASSES:
        src_dir = input_dir / cls
        if not src_dir.exists():
            print(f"[WARN] No folder found for class '{cls}' in {input_dir}")
            continue
        dest_dir = output_dir / cls
        dest_dir.mkdir(exist_ok=True)
        imgs = sorted(f for f in src_dir.iterdir() if f.suffix.lower() in IMG_EXTS)
        for i, img in enumerate(imgs):
            new_name = f"{cls}_{i+1:04d}{img.suffix.lower()}"
            shutil.copy2(img, dest_dir / new_name)
            counts[cls] += 1

    print("\n── Organized images ──────────────────────────")
    total = 0
    for cls, cnt in counts.items():
        status = "✓" if cnt >= 50 else "⚠ low" if cnt > 0 else "✗ missing"
        print(f"  {cls:<22} {cnt:>4} images  {status}")
        total += cnt
    print(f"  {'TOTAL':<22} {total:>4} images")
    print("──────────────────────────────────────────────")

    low = [cls for cls, cnt in counts.items() if cnt < 50]
    if low:
        print(f"\n[TIP] These classes have fewer than 50 images — collect more:")
        for cls in low:
            print(f"      - {cls}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="phone_dump",         help="Folder with phone photos")
    parser.add_argument("--output", default="dataset/raw_images", help="Output folder")
    parser.add_argument("--mode",   default="subfolders",
                        choices=["subfolders", "prefix"],
                        help="'subfolders': photos already in cls/ dirs. "
                             "'prefix': all in one folder, named cls_XXX.jpg")
    args = parser.parse_args()

    input_dir  = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        return

    if args.mode == "subfolders":
        organize_from_subfolders(input_dir, output_dir)
    else:
        organize_by_prefix(input_dir, output_dir)

    print(f"\n[NEXT] Open each class folder in LabelImg or Roboflow and annotate.")
    print(f"       Then run: python scripts/02_split_dataset.py")


if __name__ == "__main__":
    main()
