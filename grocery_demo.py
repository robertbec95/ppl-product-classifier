"""Live grocery demo: detect products with the SKU-110K detector, then name each one's category and colors
(and, with --brands, its brand: see brand_id.py).

    python grocery_demo.py                                  # webcam 0
    python grocery_demo.py --source 1                       # another camera (e.g. iPhone via Continuity Camera)
    python grocery_demo.py --source shelf.jpg --save out.jpg
    python grocery_demo.py --source shelf.jpg --brands      # also name brands (boxes turn orange when found)
    python grocery_demo.py --source shelf.jpg --clip        # better categories: YOLO + CLIP (see clip_probe.py)
    python grocery_demo.py --detector path/to/best.pt --classifier path/to/best.pt

Defaults to --device cpu so it can run while a model trains on the GPU; pass --device mps otherwise.
--brands runs CLIP on every crop of at least --min-brand-px, which is slow on CPU for a full shelf
(roughly 50 ms per crop); it's fine for still images and for a camera pointed at a few products.
--clip also runs CLIP, but on every crop (categories need all of them), so it's slower still on a
full shelf. With both flags, CLIP runs once per crop and both use it.
Press q to quit the live window.
"""

import argparse
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from camera_demo import pad_to_square
from product_color import dominant_colors

RUN_ROOTS = [Path("runs"), Path.home() / "runs", Path.home() / "runs" / "classify" / "runs", Path.home() / "runs" / "detect" / "runs"]


def find_weights(task, run):
    candidates = [root / task / run / "weights" / name for root in RUN_ROOTS for name in ("best.pt", "last.pt")]
    return next((w for w in candidates if w.exists()), None)


def ascii_label(text):
    # OpenCV's Hershey fonts are ASCII-only: "Nescafé" would draw as "Nescaf??".
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def annotate(frame, detector, classifier, conf, device, min_cls_conf, brand_id=None, min_brand_px=48,
             canvas=None, exclude=(), clip_cls=None):
    """Crops come from `frame`; labels are drawn on `canvas` (default: `frame` itself). Product boxes that
    mostly coincide with a box in `exclude` (e.g. a detected person) are dropped."""
    canvas = frame if canvas is None else canvas
    boxes = detector(frame, conf=conf, max_det=600, device=device, verbose=False)[0].boxes
    coords = [tuple(map(int, b.xyxy[0])) for b in boxes]
    coords = [c for c in coords if all(iou(c, e) < 0.5 for e in exclude)]
    crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in coords]
    keep = [i for i, c in enumerate(crops) if c.size]
    results = classifier([pad_to_square(crops[i]) for i in keep], device=device, verbose=False) if keep else []
    # A logo is unreadable on tiny crops, and CLIP is the slow part, so brands are only tried on big boxes.
    big = [i for i in keep if min(crops[i].shape[:2]) >= min_brand_px] if brand_id is not None else []
    emb = dict(zip(keep, clip_cls.embed([crops[i] for i in keep]))) if clip_cls is not None and keep else {}
    brands = {}
    if big:
        if clip_cls is not None and clip_cls.model is brand_id.model:  # same CLIP: reuse the embeddings
            brand_emb = np.stack([emb[i] for i in big])
        else:
            brand_emb = brand_id.embed([crops[i] for i in big])
        labels = brand_id.label(brand_emb)
        brands = {i: name for i, (name, _score) in zip(big, labels) if name}
    clip_probs = dict(zip(keep, clip_cls.probs(np.stack([emb[i] for i in keep])))) if clip_cls and keep else {}
    # Shelves can hold hundreds of products, so labels shrink with the box.
    for i, r in zip(keep, results):
        x1, y1, x2, y2 = coords[i]
        parts = [brands[i]] if i in brands else []
        if i in clip_probs:
            name, p = clip_cls.combine(clip_probs[i], r)
        else:
            name, p = r.names[r.probs.top1], float(r.probs.top1conf)
        if p >= min_cls_conf:
            parts.append(name)
        parts += [c for c, _ in dominant_colors(crops[i])]
        text = ascii_label(" ".join(parts))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 140, 255) if i in brands else (0, 200, 0), 2)
        scale = max(0.35, min(0.6, (x2 - x1) / 250))
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(canvas, (x1, y1), (x1 + w + 4, y1 + h + 6), (0, 0, 0), -1)
        cv2.putText(canvas, text, (x1 + 2, y1 + h + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1)
    return canvas, len(coords)


def load_clip_classifier(head, device, brand_id=None):
    """The YOLO + CLIP category classifier from clip_probe.py, sharing brand_id's CLIP model if given."""
    if not Path(head).exists():
        raise SystemExit(f"no CLIP classifier at {head}; run clip_probe.py first")
    from brand_id import MODEL, PRETRAINED
    from clip_probe import GroceryCLIP

    h = np.load(head)
    same = brand_id is not None and (str(h["model"]), str(h["pretrained"])) == (MODEL, PRETRAINED)
    # Share brand_id's CLIP when it's the same model; otherwise load the classifier's own (e.g. ViT-L-14).
    shared = dict(model=brand_id.model, preprocess=brand_id.preprocess) if same else {}
    clip_cls = GroceryCLIP(head, device=device, **shared)
    print(f"categories: YOLO + CLIP {clip_cls.clip_model} (CLIP weight {1 - clip_cls.yolo_weight:.1f})")
    return clip_cls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or image path")
    ap.add_argument("--detector", type=Path, default=find_weights("detect", "sku110k_ft") or find_weights("detect", "sku110k"))
    ap.add_argument("--classifier", type=Path, default=find_weights("classify", "groceries_152") or find_weights("classify", "groceries_beer") or find_weights("classify", "groceries_padded"))
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--min-cls-conf", type=float, default=0.5, help="hide the category below this confidence")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save", help="output path when --source is an image")
    ap.add_argument("--brands", action="store_true", help="also name brands with brand_id.py (slower)")
    ap.add_argument("--brand-gallery", type=Path, default=Path("data/brands/gallery"))
    ap.add_argument("--brand-threshold", type=float, default=0.66, help="below this a crop gets no brand")
    ap.add_argument("--min-brand-px", type=int, default=48, help="skip brand lookup on crops smaller than this")
    ap.add_argument("--clip", action="store_true", help="categories from YOLO + CLIP averaged (slower, more accurate)")
    ap.add_argument("--clip-head", type=Path, default=Path("models/grocery_clip_head.npz"),
                    help="classifier saved by clip_probe.py")
    args = ap.parse_args()

    if not args.detector or not args.classifier:
        raise SystemExit("Couldn't find trained weights; pass --detector and --classifier")
    print(f"detector: {args.detector}\nclassifier: {args.classifier}")
    detector, classifier = YOLO(str(args.detector)), YOLO(str(args.classifier))
    brand_id = None
    if args.brands:
        from brand_id import BrandID  # pulls in open_clip; only needed with --brands

        brand_id = BrandID(args.brand_gallery, device=args.device, threshold=args.brand_threshold)
        print(f"brands: {(~brand_id.negative).sum()} from {args.brand_gallery}")
    clip_cls = load_clip_classifier(args.clip_head, args.device, brand_id) if args.clip else None
    run = dict(conf=args.conf, device=args.device, min_cls_conf=args.min_cls_conf,
               brand_id=brand_id, min_brand_px=args.min_brand_px, clip_cls=clip_cls)

    if not args.source.isdigit():
        frame, n = annotate(cv2.imread(args.source), detector, classifier, **run)
        out = args.save or "annotated.jpg"
        cv2.imwrite(out, frame)
        print(f"{n} products -> saved {out}")
        return

    cap = cv2.VideoCapture(int(args.source))
    if not cap.isOpened():
        raise SystemExit("Couldn't open the camera. Check System Settings > Privacy & Security > Camera "
                         "and allow your terminal app / VS Code.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame, _ = annotate(frame, detector, classifier, **run)
        cv2.imshow("grocery products (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
