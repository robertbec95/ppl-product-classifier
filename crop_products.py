"""Cut every detected product out of camera snapshots, for sorting into brand gallery folders.

The brand gallery (data/brands/gallery/<brand>/) matches best against photos taken with the same camera
in the same store, so crops from store_demo.py snapshots (press `s`) make good reference photos.

    python crop_products.py                       # every snapshots/*_raw.jpg -> data/brands/inbox/
    python crop_products.py photo1.jpg photo2.jpg --min-px 64

Then move the crops you want into data/brands/gallery/<brand>/ (a new folder name = a new brand, e.g.
gallery/amstel/), and delete the rest. brand_id.py notices the changed gallery and re-embeds it on the
next run. Crops are named <snapshot>_<box>_<current guess>.jpg, so known brands are easy to spot.
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

import grocery_demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", type=Path, help="default: snapshots/*_raw.jpg")
    ap.add_argument("--out", type=Path, default=Path("data/brands/inbox"))
    ap.add_argument("--detector", type=Path,
                    default=grocery_demo.find_weights("detect", "sku110k_ft") or grocery_demo.find_weights("detect", "sku110k"))
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--min-px", type=int, default=48, help="skip crops smaller than this (logo unreadable)")
    ap.add_argument("--margin", type=float, default=0.05, help="extra border around each box, as a fraction")
    ap.add_argument("--no-guess", action="store_true", help="don't put the current brand guess in file names")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    images = args.images or sorted(Path("snapshots").glob("*_raw.jpg"))
    if not images:
        raise SystemExit("no images: pass paths, or save snapshots with `s` in store_demo.py")
    if not args.detector:
        raise SystemExit("couldn't find the product detector; pass --detector")
    detector = YOLO(str(args.detector))
    brand_id = None
    if not args.no_guess:
        from brand_id import BrandID

        brand_id = BrandID(device=args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    total = 0
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            print(f"skipping unreadable {path}")
            continue
        h, w = img.shape[:2]
        crops = []
        for i, b in enumerate(detector(img, conf=args.conf, max_det=600, device=args.device, verbose=False)[0].boxes):
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            if min(x2 - x1, y2 - y1) < args.min_px:
                continue
            mx, my = int((x2 - x1) * args.margin), int((y2 - y1) * args.margin)
            crops.append((i, img[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)]))
        stem = path.stem.removesuffix("_raw")
        # The best guess is named even under the threshold: "heineken-0.64" still helps sorting.
        scores = brand_id.scores(brand_id.embed([c for _, c in crops])) if brand_id and crops else None
        for k, (i, crop) in enumerate(crops):
            tag = ""
            if scores is not None:
                b = scores[k].argmax()
                tag = f"_{brand_id.tags[b]}-{scores[k, b]:.2f}"
            cv2.imwrite(str(args.out / f"{stem}_{i:03d}{tag}.jpg"), crop)
        print(f"{path}: {len(crops)} crops")
        total += len(crops)
    print(f"{total} crops in {args.out}/ - move the ones you want into data/brands/gallery/<brand>/")


if __name__ == "__main__":
    main()
