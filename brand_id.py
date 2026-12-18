"""Name the brand on a product crop by comparing it with reference photos (CLIP embeddings, no training).

No retail dataset labels brands, and the brand list changes, so a trained classifier is the wrong tool.
Instead the gallery from build_brand_gallery.py is embedded once with a pretrained CLIP model, and a
crop gets the brand whose gallery photos it is closest to. CLIP also reads logos/wordmarks well, so
a text prompt per brand ("a photo of Milka packaging") is mixed in with weight --text-weight.
Adding a brand = adding a folder of photos to data/brands/gallery/.

A folder whose name starts with "_" (e.g. gallery/_none/) holds things that are *not* a brand: boxes,
bags, shelf edges from the store the camera watches. A crop closest to one of those is reported as
unknown. Without them, gallery photos taken in that store pull every other crop from the same shelf
(same light, same background) towards whichever brand has the most photos.

Most products on a real shelf are not in the gallery, so a crop whose best score is under
--threshold is reported as unknown (None). `eval` measures both sides of that trade-off: accuracy on
the held-out brand photos, and how many Grocery Store Dataset packages (Arla, Tropicana, Oatly, ...:
brands we don't have) get wrongly given a brand.

    python brand_id.py eval
    python brand_id.py identify crop1.jpg crop2.jpg
    python brand_id.py eval --text-weight 0 --threshold 0.65    # image matching only

From code (crops are BGR arrays, as from OpenCV / the detector):
    ids = BrandID()
    ids(crops)  # -> [("Milka", 0.91), (None, 0.42), ...]
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

GALLERY = Path("data/brands/gallery")
TEST = Path("data/brands/test")
GSD = Path("data/GroceryStoreDataset/dataset")
MODEL, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
PAD_COLOR = (114, 114, 114)  # same letterbox grey as pad_dataset.py / camera_demo.py

# Open Food Facts tags -> what the pack says. Anything not listed is title-cased.
DISPLAY = {"coca-cola": "Coca-Cola", "m-m-s": "M&M's", "lay-s": "Lay's", "kellogg-s": "Kellogg's",
           "kitkat": "KitKat", "nescafe": "Nescafé", "president": "Président", "tuc": "TUC"}


def display_name(tag):
    return DISPLAY.get(tag, tag.replace("-", " ").title())


def pad_to_square(img):
    # CLIP's preprocessing center-crops, which would cut the top and bottom off a tall bottle.
    h, w = img.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(img, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=PAD_COLOR)


@torch.no_grad()
def embed_bgr(model, preprocess, images, device, batch=32):
    """BGR arrays -> L2-normalized CLIP image embeddings, one row per image (padded to square first)."""
    from PIL import Image

    out = []
    for i in range(0, len(images), batch):
        x = torch.stack([preprocess(Image.fromarray(cv2.cvtColor(pad_to_square(im), cv2.COLOR_BGR2RGB)))
                         for im in images[i:i + batch]]).to(device)
        out.append(torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.visual.output_dim), np.float32)


def read_bgr(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"unreadable image: {path}")
    return img


class BrandID:
    def __init__(self, gallery=GALLERY, device="cpu", text_weight=0.5, threshold=0.66, top_k=3, threads=4):
        """Defaults to CPU (and 4 threads) so it can run while a detector trains on the GPU."""
        import open_clip  # imported here so `--help` doesn't pay for it

        torch.set_num_threads(threads)
        self.device, self.text_weight, self.threshold, self.top_k = device, text_weight, threshold, top_k
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
        self.model.eval().to(device)
        self.tokenizer = open_clip.get_tokenizer(MODEL)

        self.gallery = Path(gallery)
        paths = sorted(p for p in self.gallery.glob("*/*") if p.suffix.lower() in IMAGE_EXTS)
        if not paths:
            raise SystemExit(f"no gallery images under {self.gallery}; run build_brand_gallery.py first")
        self.tags = sorted({p.parent.name for p in paths})
        self.names = [display_name(t) for t in self.tags]
        self.negative = np.array([t.startswith("_") for t in self.tags])  # "not a brand" folders
        self.gallery_emb, self.gallery_brand = self._gallery_embeddings(paths)
        self.text_emb = self._text_embeddings()

    def embed(self, images, batch=32):
        """images: BGR arrays. Returns L2-normalized embeddings, one row per image."""
        return embed_bgr(self.model, self.preprocess, images, self.device, batch)

    def _gallery_embeddings(self, paths):
        # Cache keyed on the model and the exact file list, so adding/removing photos rebuilds it.
        key = hashlib.md5(json.dumps([MODEL, PRETRAINED] + [f"{p}:{p.stat().st_size}" for p in paths]).encode())
        cache = self.gallery.parent / f".brand_emb_{key.hexdigest()[:12]}.npz"
        brand = np.array([self.tags.index(p.parent.name) for p in paths])
        if cache.exists():
            saved = np.load(cache)
            return saved["emb"], saved["brand"]
        good, images = [], []
        for i, p in enumerate(paths):
            img = cv2.imread(str(p))
            if img is not None:  # a few Open Food Facts downloads are HTML error pages, not images
                good.append(i)
                images.append(img)
        print(f"embedding {len(images)} gallery photos ({len(paths) - len(images)} unreadable skipped)...")
        emb, brand = self.embed(images), brand[good]
        for old in self.gallery.parent.glob(".brand_emb_*.npz"):
            old.unlink()
        np.savez(cache, emb=emb, brand=brand)
        return emb, brand

    @torch.no_grad()
    def _text_embeddings(self):
        # Several phrasings, averaged: single prompts are noticeably noisier.
        templates = ["a photo of {} packaging.", "a product made by {}.", "the {} logo on a package.",
                     "a {} product on a supermarket shelf."]
        emb = []
        for name in self.names:
            t = self.model.encode_text(self.tokenizer([tpl.format(name) for tpl in templates]).to(self.device))
            t = torch.nn.functional.normalize(t, dim=-1).mean(0)
            emb.append(torch.nn.functional.normalize(t, dim=0).cpu().numpy())
        return np.stack(emb)

    def scores(self, emb):
        """Brand scores, shape (n_images, n_brands): mean of the top-k gallery similarities per brand,
        plus text_weight x a rescaled text similarity (CLIP text-image cosines sit around 0.2-0.35,
        image-image ones around 0.5-0.95, so the text term is put on the image scale first)."""
        sim = emb @ self.gallery_emb.T
        image = np.full((len(emb), len(self.tags)), -1.0, np.float32)
        for b in range(len(self.tags)):
            s = sim[:, self.gallery_brand == b]
            if s.shape[1]:
                k = min(self.top_k, s.shape[1])
                image[:, b] = np.sort(s, axis=1)[:, -k:].mean(1)
        if not self.text_weight:
            return image
        text = (emb @ self.text_emb.T - 0.2) / 0.15 * 0.4 + 0.5  # ~0.2 -> 0.5, ~0.35 -> 0.9
        mixed = (image + self.text_weight * text) / (1 + self.text_weight)
        if self.negative.any() and not self.negative.all():
            # "a photo of _none packaging" means nothing, so a "not a brand" folder gets the same text
            # adjustment as the best brand: it wins exactly when the crop *looks* more like it.
            brands = np.where(~self.negative)[0]
            best = brands[mixed[:, brands].argmax(1)]
            rows = np.arange(len(emb))
            mixed[:, self.negative] = image[:, self.negative] + (mixed[rows, best] - image[rows, best])[:, None]
        return mixed

    def accept(self, s):
        """Scores (n, n_brands) -> (best column, whether it counts as a brand) per row."""
        best = s.argmax(1)
        return best, (s[np.arange(len(s)), best] >= self.threshold) & ~self.negative[best]

    def __call__(self, crops):
        """crops: BGR arrays. Returns [(brand display name or None, score)]."""
        if not len(crops):
            return []
        return self.label(self.embed(crops))

    def label(self, emb):
        """Like __call__, but from embeddings already computed with embed() (lets callers share them)."""
        if not len(emb):
            return []
        s = self.scores(emb)
        best, ok = self.accept(s)
        return [(self.names[b] if ok[i] else None, float(s[i, b])) for i, b in enumerate(best)]


def load_test(test_dir, tags):
    items = [(p, tags.index(p.parent.name)) for p in sorted(Path(test_dir).glob("*/*"))
             if p.suffix.lower() in IMAGE_EXTS and p.parent.name in tags]
    images, labels = [], []
    for p, b in items:
        img = cv2.imread(str(p))
        if img is not None:
            images.append(img)
            labels.append(b)
    return images, np.array(labels)


def load_negatives(gsd_root, tags, limit):
    """Grocery Store Dataset package photos (in-store phone shots) whose brand is not in the gallery."""
    ours = {t.replace("-", "") for t in tags}
    images = []
    for line in (gsd_root / "test.txt").read_text().splitlines():
        path = line.split(",")[0].strip()
        if "/Packages/" not in path:
            continue
        product_brand = Path(path).parent.name.split("-")[0].lower()  # "Alpro-Fresh-Soy-Milk" -> "alpro"
        if product_brand in ours:
            continue
        img = cv2.imread(str(gsd_root / path))
        if img is not None:
            images.append(img)
    rng = np.random.default_rng(0)
    if limit and len(images) > limit:
        images = [images[i] for i in sorted(rng.choice(len(images), limit, replace=False))]
    return images


def evaluate(ids, args):
    images, labels = load_test(args.test, ids.tags)
    if not len(images):
        raise SystemExit(f"no test images under {args.test}")
    negatives = load_negatives(Path(args.gsd), ids.tags, args.negatives) if Path(args.gsd).exists() else []
    print(f"{len(images)} held-out brand photos over {len(ids.tags)} brands, "
          f"{len(negatives)} out-of-gallery packages (Grocery Store Dataset)")
    pos_emb, neg_emb = ids.embed(images), ids.embed(negatives)

    for label, tw in [("image only", 0.0), ("text only", None), (f"image + text x{ids.text_weight:g}", ids.text_weight)]:
        if tw is None:  # text only: pure zero-shot, no gallery
            pos = (pos_emb @ ids.text_emb.T - 0.2) / 0.15 * 0.4 + 0.5
            neg = (neg_emb @ ids.text_emb.T - 0.2) / 0.15 * 0.4 + 0.5 if len(negatives) else np.zeros((0, 1))
            pos[:, ids.negative] = -1  # no gallery, so no "not a brand" photos either
            if len(negatives):
                neg[:, ids.negative] = -1
        else:
            saved, ids.text_weight = ids.text_weight, tw
            pos, neg = ids.scores(pos_emb), ids.scores(neg_emb) if len(negatives) else np.zeros((0, 1))
            ids.text_weight = saved
        top1 = (pos.argmax(1) == labels).mean()
        print(f"\n{label}: top-1 {top1:.1%} (no rejection)")
        if len(negatives):
            print("  threshold  brand recall  wrong brand  unknown pkgs given a brand")
            for t in args.sweep:
                kept = (pos.max(1) >= t) & ~ids.negative[pos.argmax(1)]
                right = kept & (pos.argmax(1) == labels)
                neg_kept = (neg.max(1) >= t) & ~ids.negative[neg.argmax(1)]
                print(f"  {t:9.2f}  {right.mean():12.1%}  {(kept & ~right).mean():11.1%}  "
                      f"{neg_kept.mean():26.1%}")

    pos = ids.scores(pos_emb)
    pred = pos.argmax(1)
    print(f"\nper brand at the default settings (text weight {ids.text_weight:g}, threshold {ids.threshold:g}):")
    for b, tag in enumerate(ids.tags):
        m = labels == b
        if not m.any():
            continue
        ok = (pred[m] == b) & ids.accept(pos[m])[1]
        wrong = Counter(ids.names[p] for p in pred[m][pred[m] != b])
        print(f"  {ids.names[b]:16s} n={m.sum():2d}  recall={ok.mean():4.0%}  "
              f"confused with: {', '.join(f'{n} {c}' for n, c in wrong.most_common(2))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["eval", "identify"])
    ap.add_argument("images", nargs="*", type=Path, help="for identify: crop images")
    ap.add_argument("--gallery", type=Path, default=GALLERY)
    ap.add_argument("--test", type=Path, default=TEST)
    ap.add_argument("--gsd", type=Path, default=GSD, help="Grocery Store Dataset, for out-of-gallery negatives")
    ap.add_argument("--negatives", type=int, default=400, help="max negatives to embed (0 = all)")
    ap.add_argument("--text-weight", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.66)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sweep", type=float, nargs="+", default=[0.0, 0.6, 0.63, 0.66, 0.7, 0.75])
    args = ap.parse_args()

    ids = BrandID(args.gallery, args.device, args.text_weight, args.threshold, args.top_k)
    if args.command == "eval":
        evaluate(ids, args)
        return
    if not args.images:
        ap.error("identify needs image paths")
    for path, (brand, score) in zip(args.images, ids([read_bgr(p) for p in args.images])):
        print(f"{path}: {brand or 'unknown'} ({score:.2f})")


if __name__ == "__main__":
    main()
