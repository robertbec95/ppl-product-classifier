"""Download front-of-pack photos for one product category from Open Food Facts, as an extra classifier class.

Used for categories the Grocery Store / Freiburg datasets don't have (e.g. beer, which fills real
shelves but had no class, so the classifier called it water/soda). Photos are user-submitted phone
shots of real packs. Unreadable downloads (HTML error pages) are deleted.

Output:
    <out>/<name>/<barcode>.jpg      # convert_groceries.py --off <out> splits these by barcode hash

    python fetch_off_category.py en:beers beer --n 500
"""

import argparse
import io
import time
from pathlib import Path

import requests
from PIL import Image

SEARCH = "https://search.openfoodfacts.org/search"
HEADERS = {"User-Agent": "grocery-classifier/0.1"}


def search(category, page, tries=5):
    for attempt in range(tries):
        try:
            r = requests.get(SEARCH, headers=HEADERS, timeout=30, params={
                "q": f'categories_tags:"{category}"', "page_size": 100, "page": page,
                "fields": "code,image_front_url",
            })
            r.raise_for_status()
            return r.json().get("hits", [])
        except requests.RequestException as e:
            if attempt == tries - 1:
                print(f"page {page}: search failed ({e.__class__.__name__})")
                return []
            time.sleep(10 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("category", help="Open Food Facts category tag, e.g. en:beers")
    ap.add_argument("name", help="class name to save under, e.g. beer")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", type=Path, default=Path("data/off"))
    args = ap.parse_args()

    dst_dir = args.out / args.name
    dst_dir.mkdir(parents=True, exist_ok=True)
    seen, saved, page = set(), len(list(dst_dir.glob("*.jpg"))), 1
    while saved < args.n and page <= 20:
        hits = search(args.category, page)
        if not hits:
            break
        for p in hits:
            code, url = p.get("code"), p.get("image_front_url")
            if not code or not url or code in seen:
                continue
            seen.add(code)
            dst = dst_dir / f"{code}.jpg"
            if dst.exists():
                continue
            try:
                r = requests.get(url, headers=HEADERS, timeout=30)
                r.raise_for_status()
                Image.open(io.BytesIO(r.content)).verify()
            except Exception:
                continue
            dst.write_bytes(r.content)
            saved += 1
            if saved >= args.n:
                break
            time.sleep(0.1)  # be gentle with a volunteer-run service
        print(f"\rpage {page}: {saved} images", end="", flush=True)
        page += 1
    print(f"\n{saved} images -> {dst_dir}")


if __name__ == "__main__":
    main()
