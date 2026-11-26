"""Pad a classify dataset's person crops to squares, so the model sees the whole person.

Ultralytics' classify transforms resize the short side and then center-crop a square, which on a
tall pedestrian crop keeps roughly chest-to-thighs and drops the head. Padding to a square first
keeps the full body (head and hair included) in view.

    python pad_dataset.py datasets/gender_combined datasets/gender_padded

Images that are already square are linked, not rewritten. camera_demo.py pads crops the same way
for any model trained on a dataset whose path contains "padded".
"""

import argparse
from pathlib import Path

from PIL import Image

PAD_COLOR = (114, 114, 114)  # YOLO's letterbox grey
IMAGE_EXTS = {".bmp", ".jpg", ".jpeg", ".png"}


def pad_to_square(im):
    w, h = im.size
    if w == h:
        return im
    side = max(w, h)
    out = Image.new("RGB", (side, side), PAD_COLOR)
    out.paste(im, ((side - w) // 2, (side - h) // 2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    args = ap.parse_args()

    padded = linked = 0
    for p in sorted(args.src.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = p.relative_to(args.src)
        src = p.resolve()
        with Image.open(src) as im:
            square = im.width == im.height
            if not square:
                dst = (args.dst / rel).with_suffix(".png")
                dst.parent.mkdir(parents=True, exist_ok=True)
                pad_to_square(im.convert("RGB")).save(dst)
                padded += 1
                continue
        dst = args.dst / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(src)
        linked += 1
    print(f"padded {padded}, linked {linked} already-square images -> {args.dst}")


if __name__ == "__main__":
    main()
