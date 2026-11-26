"""Grocery classification with frozen CLIP features + a linear classifier, compared with the YOLO classifier.

CLIP image embeddings (same model as brand_id.py) are computed once for train/val/test and cached.
A softmax regression is fit on train; weight decay and class balancing are picked on val. The YOLO
classifier's probabilities on the same images are then averaged with CLIP's (weight picked on val).
Everything is reported on test: overall accuracy, average per-class recall, and per-class recall.
The chosen classifier (fit on train only, so the test numbers describe it) is saved to --out for
grocery_demo.py --clip.

    python clip_probe.py
    python clip_probe.py --model ViT-L-14 --pretrained laion2b_s32b_b82k --out models/grocery_clip_L14.npz

Embeddings and YOLO predictions are cached next to the dataset; delete datasets/.clip_*.npz and
datasets/.yolo_probs.npz after changing the images or retraining YOLO.
"""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from brand_id import IMAGE_EXTS, pad_to_square

DATA = Path("datasets/groceries_padded")
HEAD = Path("models/grocery_clip_head.npz")
YOLO_WEIGHTS = next(w for w in (Path.home() / "runs/classify/groceries_152/weights/best.pt",
                                 Path.home() / "runs/classify/groceries_beer/weights/best.pt",
                                 Path.home() / "runs/classify/runs/classify/groceries_padded/weights/best.pt")
                    if w.exists())  # newest run present: all 152 classes, else 67 (beer), else the original
# The 67 classes before the Open Food Facts expansion, reported separately so results stay comparable.
ORIGINAL_WEIGHTS = Path.home() / "runs/classify/groceries_beer/weights/best.pt"


def split_files(split, names):
    paths, labels = [], []
    for i, n in enumerate(names):
        for p in sorted((DATA / split / n).iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                paths.append(p)
                labels.append(i)
    return paths, np.array(labels)


@torch.no_grad()
def clip_embed(paths, model, preprocess, device, batch=64):
    from PIL import Image

    out = []
    for i in range(0, len(paths), batch):
        ims = [Image.fromarray(cv2.cvtColor(pad_to_square(cv2.imread(str(p))), cv2.COLOR_BGR2RGB))
               for p in paths[i:i + batch]]
        x = torch.stack([preprocess(im) for im in ims]).to(device)
        out.append(torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1).cpu().numpy())
        print(f"\r  {min(i + batch, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    return np.concatenate(out)


def yolo_probs(paths, names, device):
    from ultralytics import YOLO

    model = YOLO(str(YOLO_WEIGHTS))
    imgsz = model.ckpt.get("train_args", {}).get("imgsz", 224)
    index = {n: i for i, n in model.names.items()}  # classes YOLO wasn't trained on get probability 0
    known = np.array([n in index for n in names])
    out = []
    for i in range(0, len(paths), 64):
        for r in model([str(p) for p in paths[i:i + 64]], imgsz=imgsz, device=device, verbose=False):
            probs = r.probs.data.cpu().numpy()
            out.append(np.array([probs[index[n]] if n in index else 0.0 for n in names]))
    return np.stack(out), known


def ensemble(clip, yolo, known, clip_weight):
    """Mix CLIP and YOLO probabilities when YOLO only knows some classes (`known` mask).

    YOLO only re-ranks within the classes it knows, scaled to the probability CLIP gives those classes,
    so classes YOLO never saw keep CLIP's probability instead of being pushed down. When YOLO knows
    every class this is the plain weighted average."""
    p = np.array(clip, dtype=np.float64, copy=True)
    mass = p[..., known].sum(-1, keepdims=True)
    p[..., known] = clip_weight * p[..., known] + (1 - clip_weight) * yolo[..., known] * mass
    return p


def fit_softmax(x, y, n_classes, wd, balanced, epochs=300):
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    torch.manual_seed(0)  # reproducible fits
    lin = torch.nn.Linear(x.shape[1], n_classes)
    counts = torch.bincount(y, minlength=n_classes).float()
    weight = (counts.sum() / (n_classes * counts)) if balanced else None
    opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=epochs, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lin(x * 10), y, weight=weight) + wd * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    w = lin.weight.detach().numpy() * 10  # fold the input scaling into the weights
    b = lin.bias.detach().numpy()
    return lambda z: softmax(z @ w.T + b), w, b


def softmax(logits):
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class GroceryCLIP:
    """Grocery category from CLIP features with the classifier saved by this script.

    Pass model/preprocess to share an already-loaded CLIP model (e.g. BrandID's); it must be the one
    the head was trained with."""

    def __init__(self, head=HEAD, device="cpu", model=None, preprocess=None):
        h = np.load(head)
        self.w, self.b = h["w"], h["b"]
        self.names = [str(n) for n in h["names"]]
        self.clip_model, self.clip_pretrained = str(h["model"]), str(h["pretrained"])
        self.yolo_weight = 1 - float(h["clip_weight"])  # YOLO's share in the ensemble, picked on val
        self.device = device
        if model is None:
            import open_clip

            model, _, preprocess = open_clip.create_model_and_transforms(self.clip_model, pretrained=self.clip_pretrained)
            model.eval().to(device)
        self.model, self.preprocess = model, preprocess

    def embed(self, crops):
        from brand_id import embed_bgr

        return embed_bgr(self.model, self.preprocess, crops, self.device)

    def probs(self, emb):
        """(n, n_classes) probabilities, columns in self.names order."""
        return softmax(emb @ self.w.T + self.b) if len(emb) else np.zeros((0, len(self.names)))

    def combine(self, clip_probs, yolo_result):
        """Average with one ultralytics classify result, as evaluated here. Returns (name, prob)."""
        yolo = yolo_result.probs.data.cpu().numpy()
        index = {n: i for i, n in yolo_result.names.items()}
        known = np.array([n in index for n in self.names])
        mapped = np.array([yolo[index[n]] if n in index else 0.0 for n in self.names])
        p = ensemble(clip_probs, mapped, known, 1 - self.yolo_weight)
        best = int(p.argmax())
        return self.names[best], float(p[best])


def scores(pred, y, n_classes):
    acc = (pred == y).mean()
    recall = np.array([(pred[y == c] == c).mean() for c in range(n_classes)])
    return acc, recall.mean(), recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ViT-B-32")
    ap.add_argument("--pretrained", default="laion2b_s34b_b79k")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path, default=HEAD, help="where to save the chosen classifier")
    a = ap.parse_args()

    names = sorted(d.name for d in (DATA / "train").iterdir() if d.is_dir())
    splits = {s: split_files(s, names) for s in ("train", "val", "test")}

    # Caches are keyed on the exact file list (and YOLO weights), so a changed dataset is re-embedded.
    files_key = hashlib.md5("\n".join(str(p) for s in splits.values() for p in s[0]).encode()).hexdigest()[:10]
    cache = DATA.parent / f".clip_{a.model}_{a.pretrained}_{files_key}.npz"
    if cache.exists():
        emb = dict(np.load(cache))
    else:
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(a.model, pretrained=a.pretrained)
        model.eval().to(a.device)
        emb = {}
        for s, (paths, _) in splits.items():
            print(f"embedding {s}")
            emb[s] = clip_embed(paths, model, preprocess, a.device)
        np.savez(cache, **emb)

    ykey = hashlib.md5(f"{files_key}:{YOLO_WEIGHTS}:{YOLO_WEIGHTS.stat().st_mtime}".encode()).hexdigest()[:10]
    ycache = DATA.parent / f".yolo_probs_{ykey}.npz"
    if ycache.exists():
        yp = dict(np.load(ycache))
    else:
        print(f"YOLO predictions ({YOLO_WEIGHTS})")
        yp = {}
        for s in ("val", "test"):
            yp[s], yp["known"] = yolo_probs(splits[s][0], names, a.device)
        np.savez(ycache, **yp)
    known = yp["known"].astype(bool)

    ytr, yva, yte = (splits[s][1] for s in ("train", "val", "test"))
    k = len(names)

    best = None
    print("\nval accuracy / avg recall by weight decay, class balancing:")
    for balanced in (False, True):
        for wd in (0, 1e-5, 1e-4, 1e-3, 1e-2):
            f, w, b = fit_softmax(emb["train"], ytr, k, wd, balanced)
            acc, mrec, _ = scores(f(emb["val"]).argmax(1), yva, k)
            print(f"  wd={wd:<6g} balanced={balanced!s:<5}  {acc:.1%} / {mrec:.1%}")
            if best is None or acc + mrec > best[0]:
                best = (acc + mrec, wd, balanced, f, w, b)
    _, wd, balanced, f, w, b = best
    print(f"chosen: wd={wd:g} balanced={balanced}")

    cv, ct = f(emb["val"]), f(emb["test"])
    best_w = max(np.linspace(0, 1, 11), key=lambda w: sum(scores(ensemble(cv, yp["val"], known, w).argmax(1), yva, k)[:2]))
    print(f"ensemble weight on CLIP (picked on val): {best_w:.1f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, w=w, b=b, names=np.array(names), model=a.model, pretrained=a.pretrained, clip_weight=best_w)
    print(f"saved classifier -> {a.out}")

    results = {"YOLO": yp["test"].argmax(1), "CLIP": ct.argmax(1),
               "ensemble": ensemble(ct, yp["test"], known, best_w).argmax(1)}
    groups = {"all": np.ones(k, bool)}
    if not known.all():  # classes the YOLO model was / wasn't trained on
        groups.update({f"YOLO-known ({known.sum()})": known, f"CLIP-only ({(~known).sum()})": ~known})
    elif ORIGINAL_WEIGHTS.exists() and ORIGINAL_WEIGHTS != YOLO_WEIGHTS:
        import torch as _t

        orig = set(_t.load(ORIGINAL_WEIGHTS, map_location="cpu", weights_only=False)["model"].names.values())
        o = np.array([n in orig for n in names])
        groups.update({f"original ({o.sum()})": o, f"new ({(~o).sum()})": ~o})
        known = o  # mark the new classes in the per-class table
    rec = {}
    for g, mask in groups.items():
        sel = mask[yte]
        print(f"\nTEST {g} classes (n={sel.sum()})")
        for name, pred in results.items():
            acc = (pred[sel] == yte[sel]).mean()
            rec[name] = scores(pred, yte, k)[2]
            print(f"  {name:<9} accuracy {acc:.1%}   avg per-class recall {rec[name][mask].mean():.1%}")

    print(f"\n{'class':>18} {'n':>4}  {'YOLO':>5} {'CLIP':>5} {'ens':>5}")
    for c in np.argsort(rec["ensemble"]):
        print(f"{names[c]:>18} {(yte == c).sum():4d}  " + " ".join(f"{rec[m][c]:5.0%}" for m in results)
              + ("" if known[c] else "  (new)"))


if __name__ == "__main__":
    main()
