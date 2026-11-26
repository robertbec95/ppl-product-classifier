"""Merge the Grocery Store Dataset and Freiburg Groceries into one Ultralytics classify dataset.

Grocery Store Dataset (Klasson et al.): in-store phone photos of fruit, vegetables and dairy packages.
    GroceryStoreDataset/dataset/{train,val,test}.txt   # "<path>, <fine id>, <coarse id>"
    GroceryStoreDataset/dataset/classes.csv            # fine/coarse names; we use the 43 coarse classes
Freiburg Groceries: 25 packaged-goods categories, no official split.
    freiburg/images/<CATEGORY>/<image>.png
Optional Open Food Facts classes (fetch_off_category.py), split by barcode hash: --off data/off
    off/<class>/<barcode>.jpg

Class names are lower_snake_case, so the categories both datasets have (juice, milk) merge.

Output:
    <out>/{train,val,test}/<class>/<source>_<image>

    python convert_groceries.py data/GroceryStoreDataset data/freiburg --off data/off --out datasets/groceries
    python pad_dataset.py datasets/groceries datasets/groceries_padded
    yolo classify train model=yolo11n-cls.pt data=datasets/groceries_padded imgsz=224 device=mps
"""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXTS = {".bmp", ".jpg", ".jpeg", ".png"}


def class_name(name):
    return name.strip().lower().replace("-", "_")


def split_for(key, val_frac, test_frac):
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000 / 1000
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


def grocery_store(root):
    root = root / "dataset"
    with open(root / "classes.csv", newline="") as f:
        rows = list(csv.reader(f))[1:]
    coarse = {int(r[3]): class_name(r[2]) for r in rows}
    for split in ("train", "val", "test"):
        for line in (root / f"{split}.txt").read_text().splitlines():
            path, _fine, coarse_id = (s.strip() for s in line.split(","))
            # The official val split is tiny (several classes have none); its test split was shot in separate
            # sessions from train, so lending part of it to val keeps val honest.
            # File names repeat across the official splits, so the original split goes into the output name.
            dst_split = "val" if split == "test" and split_for(path, 0.4, 0) == "val" else split
            yield root / path, dst_split, coarse[int(coarse_id)], f"{split}_{Path(path).name}"


def freiburg(root, val_frac, test_frac):
    for image in sorted((root / "images").rglob("*")):
        if image.suffix.lower() in IMAGE_EXTS:
            yield image, split_for(image.name, val_frac, test_frac), class_name(image.parent.name), image.name


def open_food_facts(root, val_frac, test_frac):
    for image in sorted(root.glob("*/*")):
        if image.suffix.lower() in IMAGE_EXTS:
            yield image, split_for(image.stem, val_frac, test_frac), class_name(image.parent.name), image.name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grocery_store", type=Path, help="the cloned GroceryStoreDataset folder")
    ap.add_argument("freiburg", type=Path, help="the extracted Freiburg folder (contains images/)")
    ap.add_argument("--off", type=Path, help="folder from fetch_off_category.py (extra classes)")
    ap.add_argument("--out", type=Path, default=Path("datasets/groceries"))
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.15)
    args = ap.parse_args()

    sources = {
        "gsd": grocery_store(args.grocery_store),
        "frb": freiburg(args.freiburg, args.val, args.test),
    }
    if args.off:
        sources["off"] = open_food_facts(args.off, args.val, args.test)
    counts = Counter()
    for source, items in sources.items():
        for image, split, cls, name in items:
            dst = args.out / split / cls / f"{source}_{name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(image.resolve())
            counts[(split, cls)] += 1

    per_class = defaultdict(dict)
    for (split, cls), n in counts.items():
        per_class[cls][split] = n
    for cls in sorted(per_class):
        s = per_class[cls]
        print(f"  {cls:14s} train={s.get('train', 0):4d}  val={s.get('val', 0):3d}  test={s.get('test', 0):3d}")
    print(f"\n{len(per_class)} classes, {sum(counts.values())} images -> {args.out.resolve()}")


if __name__ == "__main__":
    main()
