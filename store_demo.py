"""One camera, both pipelines: people (gender / age / clothing color) and products (category / colors /
optional brand) in the same window.

    python store_demo.py                                    # webcam 0
    python store_demo.py --source 1                         # another camera (e.g. iPhone via Continuity Camera)
    python store_demo.py --source shelf.jpg --save out.jpg
    python store_demo.py --brands                           # also name product brands (slower)
    python store_demo.py --clip                             # better product categories: YOLO + CLIP
    python store_demo.py --no-products                      # people only (same as camera_demo.py)
    python store_demo.py --no-people                        # products only (same as grocery_demo.py)

People get magenta boxes; products green (orange when a brand was recognized). Each pipeline reads the
untouched frame, so one's boxes and labels never leak into the other's crops. Product boxes that mostly
cover a detected person are dropped. Press q to quit the live window.
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

import camera_demo
import grocery_demo

PERSON_COLOR = (255, 0, 255)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or image path")
    ap.add_argument("--save", help="output path when --source is an image")
    ap.add_argument("--device", default="mps", help="mps (GPU) by default; use cpu while a model trains")
    ap.add_argument("--no-people", action="store_true")
    ap.add_argument("--no-products", action="store_true")
    # people
    ap.add_argument("--person-detector", default="yolo11n.pt")
    ap.add_argument("--person-conf", type=float, default=0.5)
    ap.add_argument("--model", action="append", default=[], metavar="TASK=WEIGHTS",
                    help="person attribute model; default: every trained one found")
    # products
    ap.add_argument("--product-detector", type=Path,
                    default=grocery_demo.find_weights("detect", "sku110k_ft") or grocery_demo.find_weights("detect", "sku110k"))
    ap.add_argument("--classifier", type=Path, default=grocery_demo.find_weights("classify", "groceries_152") or grocery_demo.find_weights("classify", "groceries_beer") or grocery_demo.find_weights("classify", "groceries_padded"))
    ap.add_argument("--product-conf", type=float, default=0.4)
    ap.add_argument("--min-cls-conf", type=float, default=0.5)
    ap.add_argument("--brands", action="store_true")
    ap.add_argument("--brand-threshold", type=float, default=0.66)
    ap.add_argument("--min-brand-px", type=int, default=48)
    ap.add_argument("--clip", action="store_true", help="product categories from YOLO + CLIP (slower, more accurate)")
    ap.add_argument("--clip-head", type=Path, default=Path("models/grocery_clip_head.npz"))
    args = ap.parse_args()

    people = products = None
    if not args.no_people:
        paths = dict(m.split("=", 1) for m in args.model) if args.model else camera_demo.find_models()
        if not paths:
            raise SystemExit("No person attribute models found; pass --model gender=path/to/best.pt or --no-people")
        for task, w in paths.items():
            print(f"{task}: {w}")
        people = dict(detector=YOLO(args.person_detector), conf=args.person_conf, device=args.device,
                      classifiers={t: YOLO(str(w)) for t, w in paths.items()})
    if not args.no_products:
        if not args.product_detector or not args.classifier:
            raise SystemExit("Couldn't find product weights; pass --product-detector/--classifier or --no-products")
        print(f"product detector: {args.product_detector}\ngrocery classifier: {args.classifier}")
        brand_id = None
        if args.brands:
            from brand_id import BrandID

            brand_id = BrandID(device=args.device, threshold=args.brand_threshold)
            print(f"brands: {(~brand_id.negative).sum()}")
        clip_cls = grocery_demo.load_clip_classifier(args.clip_head, args.device, brand_id) if args.clip else None
        products = dict(detector=YOLO(str(args.product_detector)), classifier=YOLO(str(args.classifier)),
                        conf=args.product_conf, device=args.device, min_cls_conf=args.min_cls_conf,
                        brand_id=brand_id, min_brand_px=args.min_brand_px, clip_cls=clip_cls)
    if people is None and products is None:
        raise SystemExit("--no-people and --no-products together leave nothing to do")

    def annotate(frame):
        canvas = frame.copy()
        boxes = []
        if people:
            boxes = camera_demo.detect_people(frame, people["detector"], people["conf"], people["device"])
            camera_demo.annotate(frame, people["detector"], people["classifiers"], people["conf"],
                                 people["device"], canvas=canvas, boxes=boxes, color=PERSON_COLOR)
        n_products = 0
        if products:
            _, n_products = grocery_demo.annotate(frame, **products, canvas=canvas, exclude=boxes)
        return canvas, len(boxes), n_products

    if not args.source.isdigit():
        frame = cv2.imread(args.source)
        if frame is None:
            raise SystemExit(f"Couldn't read {args.source}")
        canvas, n_people, n_products = annotate(frame)
        out = args.save or "annotated.jpg"
        cv2.imwrite(out, canvas)
        print(f"{n_people} people, {n_products} products -> saved {out}")
        return

    cap = cv2.VideoCapture(int(args.source))
    if not cap.isOpened():
        raise SystemExit("Couldn't open the camera. Check System Settings > Privacy & Security > Camera "
                         "and allow your terminal app / VS Code.")
    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            # Otherwise a camera that opens but sends nothing (permission, or in use by another app) looks
            # exactly like pressing q.
            print(f"Camera stopped sending frames after {frames} frames"
                  + (" - is another app (FaceTime, Zoom, ...) using it?" if frames == 0 else ""))
            break
        frames += 1
        canvas, _, _ = annotate(frame)
        cv2.imshow("people + products (q to quit, s to save)", canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print(f"quit after {frames} frames")
            break
        if key == ord("s"):
            # The raw frame can be re-run later (e.g. with other thresholds); the annotated one shows what was seen.
            stamp = time.strftime("%Y%m%d-%H%M%S")
            Path("snapshots").mkdir(exist_ok=True)
            cv2.imwrite(f"snapshots/{stamp}_raw.jpg", frame)
            cv2.imwrite(f"snapshots/{stamp}_annotated.jpg", canvas)
            print(f"saved snapshots/{stamp}_raw.jpg and _annotated.jpg")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
