"""Convert SKU-110K (dense retail shelf photos) into Ultralytics detect format, one class: "product".

SKU-110K layout (as distributed in SKU110K_fixed.tar.gz):
    SKU110K_fixed/images/<split>_<n>.jpg
    SKU110K_fixed/annotations/annotations_<split>.csv   # image,x1,y1,x2,y2,class,image_width,image_height

Output:
    <out>/images/{train,val,test}/<image>
    <out>/labels/{train,val,test}/<image>.txt
    <out>/data.yaml

The raw photos are ~3000px wide, far more than training at imgsz=640 can use, so they're shrunk to
--max-side on the way (boxes are normalized, so labels don't change). --limit subsamples each split
to keep training feasible on an 8 GB M1.

    python convert_sku110k.py data/sku110k_raw/SKU110K_fixed datasets/sku110k --limit 3000
    yolo detect train model=yolo11n.pt data=datasets/sku110k/data.yaml imgsz=640 device=mps
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

SPLITS = {"train": "train", "val": "val", "test": "test"}


def read_boxes(csv_path):
    boxes = defaultdict(list)
    with open(csv_path, newline="") as f:
        for name, x1, y1, x2, y2, _cls, w, h in csv.reader(f):
            x1, y1, x2, y2, w, h = map(float, (x1, y1, x2, y2, w, h))
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes[name].append(((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="the SKU110K_fixed directory")
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="max images per split for train (val/test get a quarter)")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    for split, csv_split in SPLITS.items():
        boxes = read_boxes(args.src / "annotations" / f"annotations_{csv_split}.csv")
        names = sorted(boxes)
        limit = args.limit if split == "train" else args.limit // 4
        if limit and len(names) > limit:
            names = sorted(rng.sample(names, limit))

        img_dir, lbl_dir = args.out / "images" / split, args.out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        skipped = 0
        for name in names:
            try:
                with Image.open(args.src / "images" / name) as im:
                    # The CSV's width/height match the stored pixels, so drop EXIF rotation rather than apply it.
                    im = im.convert("RGB")
                    im.thumbnail((args.max_side, args.max_side))
                    im.save(img_dir / name, quality=90)
            except OSError:  # a handful of SKU-110K images are truncated
                skipped += 1
                continue
            (lbl_dir / name).with_suffix(".txt").write_text(
                "".join(f"0 {x:.5f} {y:.5f} {w:.5f} {h:.5f}\n" for x, y, w, h in boxes[name]))
        n_boxes = sum(len(boxes[n]) for n in names)
        print(f"{split}: {len(names) - skipped} images, {n_boxes} boxes ({skipped} unreadable skipped)")

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: product\n")
    print(f"wrote {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
