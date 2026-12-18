# ppl-product-classifier

Computer vision for a store camera: find the **products** on a shelf and say what each one is (category, colors, brand), and find the **people** in frame and describe them (gender, age group, clothing color). Everything runs locally on a laptop (developed on an 8 GB Apple M1).

```
shelf photo / camera frame
  └─ SKU-110K product detector (YOLO11n)          → one box per product
       ├─ grocery classifier (YOLO11n-cls + CLIP)  → category, 152 classes
       ├─ product_color.py                         → dominant colors
       └─ brand_id.py (CLIP gallery matching)      → brand, or "unknown"
  └─ person detector (YOLO11n, COCO)              → one box per person
       └─ PETA attribute classifiers               → gender, age, clothing color
```

## Results

**Product detector**: YOLO11n trained on SKU-110K (dense shelf photos, one class "product"), 47 epochs.

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.886 | 0.816 | 0.883 | 0.530 |

**Grocery classifier**: 152 categories, 19,242 images (Grocery Store Dataset + Freiburg Groceries + Open Food/Beauty/Products/Pet Food Facts). Test set, 3,491 images:

| Model | All 152 | Original 67 | New 85 | 171-crop shelf |
|---|---|---|---|---|
| YOLO11n-cls alone | 70.4% | 83.0% | 46.1% | ~2.6 s |
| YOLO + CLIP ViT-B/32 (default `--clip`) | 84.3% | 92.0% | 69.5% | ~9 s |
| YOLO + CLIP ViT-L/14 | **91.9%** | **96.7%** | **82.7%** | ~42 s |

The "original 67" are the Grocery Store / Freiburg categories plus beer; the "new 85" were added from the Open *Facts databases (drinks, dairy, bakery, meat, condiments, toiletries, household, pet food). The CLIP models are frozen; only a linear softmax head is trained on top, then averaged with YOLO (weight picked on validation). Full per-class tables: `clip_probe_152_yolo152.txt` (B/32) and `clip_probe_L14_yolo152.txt` (L/14).

Known weak spots: lotions / shampoos / creams, spirits, crackers vs biscuits, and multipacks (cardboard beer cases read as "chocolate"). Small crops on a dense shelf get confused more than the test photos suggest.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install ultralytics open_clip_torch opencv-python numpy torch
```

Tested with Python 3.11, ultralytics 8.4, open_clip_torch 3.3, torch 2.14.

Model weights (`*.pt`) and datasets are not in the repo (too large). The demos look for trained weights under `runs/` or `~/runs/` (`detect/sku110k_ft`, `classify/groceries_152`); pass `--detector` / `--classifier` to point elsewhere. The CLIP classifier heads are small and included in `models/`.

## Usage

```bash
# Products: detect + category + colors
python grocery_demo.py --source shelf.jpg --save out.jpg
python grocery_demo.py --source shelf.jpg --clip                                     # YOLO + CLIP B/32
python grocery_demo.py --source shelf.jpg --clip --clip-head models/grocery_clip_L14.npz  # most accurate, slow
python grocery_demo.py --source shelf.jpg --brands                                   # also name brands

# People: detect + attributes
python camera_demo.py                     # webcam
python camera_demo.py --source bus.jpg --save out.jpg

# Both in one window
python store_demo.py --source 1           # e.g. iPhone via Continuity Camera
```

`--source` takes a camera index or an image path. Demos default to CPU (`--device mps` for the Apple GPU). Press `q` to quit the live window; in `store_demo.py`, `s` saves the current frame (raw and annotated) to `snapshots/`.

## Rebuilding the data and models

| Step | Script |
|---|---|
| Product detector data | `convert_sku110k.py`, then `yolo detect train model=yolo11n.pt data=datasets/sku110k/data.yaml imgsz=640` |
| Extra grocery classes | `build_off_classes.py` (85 categories), `fetch_off_category.py` (one category, e.g. beer) |
| Grocery classifier data | `convert_groceries.py`, then `pad_dataset.py` |
| Grocery classifier | `yolo classify train model=yolo11n-cls.pt data=datasets/groceries_padded imgsz=224 epochs=60 patience=15` |
| CLIP head + ensemble | `clip_probe.py` (add `--model ViT-L-14 --pretrained laion2b_s32b_b82k --out models/grocery_clip_L14.npz` for L/14) |
| Brand gallery | `build_brand_gallery.py`, evaluated with `python brand_id.py eval` |
| Brands from your own camera | `crop_products.py` cuts every product out of `snapshots/` into `data/brands/inbox/` for sorting into gallery folders |
| Person attributes | `convert_peta.py`, `pad_dataset.py`, then `yolo classify train ... imgsz=128` |
| Per-class evaluation | `eval_per_class.py <weights> <dataset>` |

Each script's docstring has the details and the expected folder layout.

## Notes

- **Brands** aren't a trained classifier: crops are matched by CLIP embedding against a folder of reference photos per brand (`data/brands/gallery/<brand>/`), mixed with a text prompt per brand. Adding a brand means adding a folder of photos. Crops scoring under the threshold (default 0.66) are reported as unknown.
- **Store-specific galleries**: reference photos taken with the store's own camera match that store far better, but they also pull every other crop from the same shelf (same light and background) towards the brand with the most photos. A folder starting with `_` (e.g. `gallery/_none/`) holds crops that are *not* a brand (boxes, bags, shelf edges); a crop closest to it is reported as unknown. Keep about 10 varied photos per brand, including side and back views.
- **Colors** are a rule on HSV pixels, not a model, using the same 11 color names as the PETA person models.
- **Training on an 8 GB M1**: the SKU-110K detector diverged to NaN at batch 8 as MPS memory ran out; batch 4 trained stably.

## Data sources

[SKU-110K](https://github.com/eg4000/SKU110K_CVPR19) · [Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset) · [Freiburg Groceries](http://aisdatasets.informatik.uni-freiburg.de/freiburg_groceries_dataset/) · [Open Food Facts](https://world.openfoodfacts.org) and its sister sites (Beauty, Products, Pet Food) · [PETA](http://mmlab.ie.cuhk.edu.hk/projects/PETA.html) · CLIP weights from [OpenCLIP](https://github.com/mlfoundations/open_clip) (LAION-2B). Check each dataset's license before reuse.
