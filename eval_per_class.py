"""Per-class recall and confusions for a classify model on a dataset's test split.

    python eval_per_class.py runs/classify/age_padded/weights/best.pt datasets/age_padded
"""

import sys
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

weights, data = sys.argv[1], Path(sys.argv[2]) / "test"
model = YOLO(weights)
imgsz = model.ckpt.get("train_args", {}).get("imgsz", 128)  # evaluate at the size the model was trained at
conf, tot = Counter(), Counter()
names = sorted(d.name for d in data.iterdir() if d.is_dir())
for name in names:
    imgs = [str(p) for p in (data / name).iterdir()]
    for i in range(0, len(imgs), 64):
        for r in model(imgs[i:i + 64], imgsz=imgsz, device="mps", verbose=False):
            conf[(name, r.names[r.probs.top1])] += 1
            tot[name] += 1

print(f"overall accuracy: {sum(conf[(n, n)] for n in names) / sum(tot.values()):.1%}")
print(f"average per-class recall: {sum(conf[(n, n)] / tot[n] for n in names) / len(names):.1%}")
for t in names:
    top = [(p, c) for (tt, p), c in conf.most_common() if tt == t and p != t][:2]
    print(f"{t:>9}  n={tot[t]:4d}  recall={conf[(t, t)] / tot[t]:4.0%}  confused with: "
          + ", ".join(f"{p} {c}" for p, c in top))
