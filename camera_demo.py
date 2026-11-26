"""Live person-attribute demo: detect people with YOLO, then classify each crop.

    python camera_demo.py                                  # webcam 0, every trained attribute model found
    python camera_demo.py --source 1                       # another camera (e.g. iPhone via Continuity Camera)
    python camera_demo.py --source bus.jpg --save out.jpg  # run on an image instead
    python camera_demo.py --model gender=path/to/best.pt   # pick models explicitly

Press q to quit the live window.
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

TASKS = ["gender", "age", "upper_color", "lower_color"]
RUN_DIRS = [Path("runs/classify"), Path.home() / "runs/classify", Path.home() / "runs/classify/runs/classify"]


def find_models():
    # A "<task>_padded" run (trained on square-padded crops) wins over the plain "<task>" run.
    models = {}
    for task in TASKS:
        candidates = [d / run / "weights" / name
                      for run in (f"{task}_padded", task) for d in RUN_DIRS for name in ("best.pt", "last.pt")]
        found = next((w for w in candidates if w.exists()), None)
        if found:
            models[task] = found
    return models


def trained_on_padded(model):
    return "padded" in str(model.ckpt.get("train_args", {}).get("data", ""))


def pad_to_square(crop):
    # Same as pad_dataset.py: grey borders instead of letting the classifier center-crop the head away.
    h, w = crop.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(crop, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def detect_people(frame, detector, conf, device):
    """Person boxes as (x1, y1, x2, y2) ints (COCO class 0)."""
    boxes = detector(frame, classes=[0], conf=conf, device=device, verbose=False)[0].boxes
    return [tuple(map(int, b.xyxy[0])) for b in boxes]


def annotate(frame, detector, classifiers, conf, device, canvas=None, boxes=None, color=(0, 200, 0)):
    """Crops come from `frame`; labels are drawn on `canvas` (default: `frame` itself), so another demo
    can draw on the same picture. Pass `boxes` to reuse person boxes already detected."""
    canvas = frame if canvas is None else canvas
    if boxes is None:
        boxes = detect_people(frame, detector, conf, device)
    for x1, y1, x2, y2 in boxes:
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        padded = pad_to_square(crop)
        labels = []
        for task, model in classifiers.items():
            r = model(padded if trained_on_padded(model) else crop, device=device, verbose=False)[0]
            labels.append(f"{r.names[r.probs.top1]} {r.probs.top1conf:.0%}")
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        for i, text in enumerate(labels):
            y = y1 + 18 + i * 20
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(canvas, (x1, y - h - 4), (x1 + w + 6, y + 4), (0, 0, 0), -1)
            cv2.putText(canvas, text, (x1 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or image path")
    ap.add_argument("--model", action="append", default=[], metavar="TASK=WEIGHTS")
    ap.add_argument("--detector", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--save", help="output path when --source is an image")
    args = ap.parse_args()

    paths = dict(m.split("=", 1) for m in args.model) if args.model else find_models()
    if not paths:
        raise SystemExit("No trained attribute models found; pass --model gender=path/to/best.pt")
    for task, w in paths.items():
        print(f"{task}: {w}")
    classifiers = {task: YOLO(str(w)) for task, w in paths.items()}
    detector = YOLO(args.detector)

    if not args.source.isdigit():
        frame = annotate(cv2.imread(args.source), detector, classifiers, args.conf, args.device)
        out = args.save or "annotated.jpg"
        cv2.imwrite(out, frame)
        print(f"Saved {out}")
        return

    cap = cv2.VideoCapture(int(args.source))
    if not cap.isOpened():
        raise SystemExit("Couldn't open the camera. Check System Settings > Privacy & Security > Camera "
                         "and allow your terminal app / VS Code.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("person attributes (q to quit)", annotate(frame, detector, classifiers, args.conf, args.device))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
