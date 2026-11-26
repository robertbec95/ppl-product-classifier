"""Download front-of-pack reference photos per brand from Open Food Facts, for brand_id.py.

Open Food Facts photos are user-submitted phone shots of real packs, which is close to what the
detector crops look like. Products tagged with more than one brand in BRANDS are skipped (except that
Coca-Cola, also the parent company of Fanta, Sprite, Schweppes, ..., yields to the more specific brand).

Output:
    <out>/{gallery,test}/<brand>/<barcode>.jpg    # --test-per-brand images held out per brand

    python build_brand_gallery.py --out data/brands
"""

import argparse
import hashlib
import time
from pathlib import Path

import requests

SEARCH = "https://search.openfoodfacts.org/search"
HEADERS = {"User-Agent": "person-attributes-brand-gallery/0.1"}

# Open Food Facts brand tags (lowercase, punctuation -> "-"). Product brands, not parent companies:
# a KitKat pack shows "KitKat", not "Nestlé".
BRANDS = [
    "coca-cola", "pepsi", "fanta", "sprite", "schweppes", "red-bull", "monster-energy",
    "nescafe", "jacobs", "lavazza", "lipton",
    "kitkat", "milka", "lindt", "toblerone", "ritter-sport", "kinder", "nutella", "m-m-s", "snickers", "twix",
    "haribo", "oreo", "tuc",
    "lay-s", "pringles", "doritos",
    "kellogg-s", "nesquik",
    "heinz", "barilla", "knorr", "maggi", "bonduelle",
    "activia", "alpro", "philadelphia", "president",
    "evian", "heineken",
]
PARENTS = {"coca-cola"}


def search(brand, page, tries=5):
    for attempt in range(tries):
        try:
            r = requests.get(SEARCH, headers=HEADERS, timeout=30, params={
                "q": f"brands_tags:{brand}", "page_size": 100, "page": page,
                "fields": "code,brands_tags,image_front_url",
            })
            r.raise_for_status()
            return r.json().get("hits", [])
        except requests.RequestException as e:
            if attempt == tries - 1:
                print(f"{brand}: search failed ({e.__class__.__name__}), skipping")
                return []
            time.sleep(10 * (attempt + 1))


def fetch_products(brand, want):
    products, page = [], 1
    while len(products) < want and page <= 5:
        hits = search(brand, page)
        if not hits:
            break
        for p in hits:
            ours = set(p.get("brands_tags") or []) & set(BRANDS)
            if len(ours) > 1:
                ours -= PARENTS
            if ours == {brand} and p.get("image_front_url"):
                products.append(p)
        page += 1
    return products[:want]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/brands"))
    ap.add_argument("--per-brand", type=int, default=40)
    ap.add_argument("--test-per-brand", type=int, default=10)
    args = ap.parse_args()

    for brand in BRANDS:
        products = fetch_products(brand, args.per_brand)
        # Hash the barcode so the gallery/test split doesn't depend on search result order.
        products.sort(key=lambda p: hashlib.md5(p["code"].encode()).hexdigest())
        saved = 0
        for i, p in enumerate(products):
            split = "test" if i < args.test_per_brand else "gallery"
            dst = args.out / split / brand / f"{p['code']}.jpg"
            if dst.exists():
                saved += 1
                continue
            try:
                r = requests.get(p["image_front_url"], headers=HEADERS, timeout=30)
                r.raise_for_status()
            except requests.RequestException:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(r.content)
            saved += 1
            time.sleep(0.1)  # be gentle with a volunteer-run service
        print(f"{brand:15s} {saved:3d} images ({min(saved, args.test_per_brand)} held out for test)")


if __name__ == "__main__":
    main()
