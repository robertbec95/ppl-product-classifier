"""Download photos for many extra product categories from Open Food Facts and its sister sites, so the
grocery classifier covers a whole supermarket (drinks, dairy, bakery, meat, condiments, toiletries,
household, pet food), not just the Grocery Store / Freiburg categories.

Sources (same API, user-submitted phone photos of real packs):
    food   Open Food Facts           (search-a-licious API)
    beauty Open Beauty Facts         (v2 API)
    home   Open Products Facts       (v2 API; household goods)
    pet    Open Pet Food Facts       (v2 API)

A product is kept only if exactly one of our categories applies to it: CLASSES below plus EXISTING
(the categories the classifier already has from other datasets). So a shower gel also tagged as soap,
or an iced tea also tagged as tea, is dropped instead of becoming a contradictory label. Products are
picked in barcode-hash order, so reruns are stable, and already-downloaded files are kept.

Output (fed to convert_groceries.py --off data/off, which splits by barcode hash):
    <out>/<class>/<barcode>.jpg
    <out>/_meta/<class>.json        # search results, cached; delete to refetch

    python build_off_classes.py --dry-run      # counts only
    python build_off_classes.py --per-class 100
"""

import argparse
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

HEADERS = {"User-Agent": "grocery-classifier/0.1"}
SITES = {"beauty": "openbeautyfacts", "home": "openproductsfacts", "pet": "openpetfoodfacts"}

# class name -> (source, category tag). Leaf-ish categories that don't contain one another.
CLASSES = {
    # drinks
    "red_wine": ("food", "en:red-wines"), "white_wine": ("food", "en:white-wines"),
    "rose_wine": ("food", "en:rose-wines"), "sparkling_wine": ("food", "en:sparkling-wines"),
    "whisky": ("food", "en:whisky"), "vodka": ("food", "en:vodka"), "rum": ("food", "en:rums"),
    "gin": ("food", "en:gins"), "liqueur": ("food", "en:liqueurs"), "cider": ("food", "en:ciders"),
    "energy_drink": ("food", "en:energy-drinks"), "iced_tea": ("food", "en:iced-teas"),
    "syrup": ("food", "en:syrups"), "almond_milk": ("food", "en:almond-based-drinks"),
    # dairy, eggs, frozen
    "cheese": ("food", "en:cheeses"), "butter": ("food", "en:butters"), "cream": ("food", "en:creams"),
    "eggs": ("food", "en:eggs"), "ice_cream": ("food", "en:ice-creams"), "margarine": ("food", "en:margarines"),
    "frozen_vegetables": ("food", "en:frozen-vegetables"), "fries": ("food", "en:fries"),
    "pizza": ("food", "en:pizzas"),
    # bakery, snacks, breakfast
    "bread": ("food", "en:breads"), "pastries": ("food", "en:viennoiseries"), "biscuits": ("food", "en:biscuits"),
    "crackers": ("food", "en:crackers"), "popcorn": ("food", "en:popcorn"),
    "cereal_bar": ("food", "en:cereal-bars"), "dried_fruit": ("food", "en:dried-fruits"),
    "chewing_gum": ("food", "en:chewing-gum"), "rice_cakes": ("food", "en:puffed-rice-cakes"),
    "peanut_butter": ("food", "en:peanut-butters"), "chocolate_spread": ("food", "en:cocoa-and-hazelnuts-spreads"),
    "hot_chocolate": ("food", "en:cocoa-and-chocolate-powders"),
    # meat
    "ham": ("food", "en:hams"), "sausages": ("food", "en:sausages"), "bacon": ("food", "en:bacon"),
    "pate": ("food", "en:liver-pates"),
    # meals, pantry, condiments
    "soup": ("food", "en:soups"), "instant_noodles": ("food", "en:instant-noodles"),
    "couscous": ("food", "en:couscous"), "lentils": ("food", "en:lentils"), "quinoa": ("food", "en:quinoa"),
    "tofu": ("food", "en:tofu"), "hummus": ("food", "en:hummus"),
    "olives": ("food", "en:olives"), "mayonnaise": ("food", "en:mayonnaises"), "ketchup": ("food", "en:ketchup"),
    "mustard": ("food", "en:mustards"), "salad_dressing": ("food", "en:salad-dressings"),
    "soy_sauce": ("food", "en:soy-sauces"), "pesto": ("food", "en:pestos"), "salt": ("food", "en:salts"),
    "stock_cubes": ("food", "en:bouillon-cubes"),
    "baby_food": ("food", "en:baby-foods"), "infant_formula": ("food", "en:infant-formulas"),
    # personal care
    "shampoo": ("beauty", "en:shampoos"), "conditioner": ("beauty", "en:hair-conditioners"),
    "shower_gel": ("beauty", "en:shower-gels"), "soap": ("beauty", "en:soaps"),
    "deodorant": ("beauty", "en:deodorants"), "toothpaste": ("beauty", "en:toothpastes"),
    "mouthwash": ("beauty", "en:mouthwash"), "face_cream": ("beauty", "en:facial-creams"),
    "body_lotion": ("beauty", "en:body-creams"), "hand_cream": ("beauty", "en:hand-creams"),
    "sunscreen": ("beauty", "en:sunscreen"), "lip_balm": ("beauty", "en:lip-balms"),
    "perfume": ("beauty", "en:perfumes"), "nail_polish": ("beauty", "en:nail-polishes"),
    "hair_dye": ("beauty", "en:hair-dyes"), "wet_wipes": ("beauty", "en:moist-wipes"),
    "shaving": ("beauty", "en:shaving"),
    # household
    "toilet_paper": ("home", "en:toilet-papers"), "diapers": ("home", "en:diapers"),
    "dish_soap": ("home", "en:dish-detergent-soap"), "laundry_detergent": ("home", "en:laundry-detergents"),
    "cleaning_product": ("home", "en:household-cleaning-products"),
    "sanitary_pads": ("home", "en:feminine-pads-protectors"), "toothbrush": ("home", "en:toothbrushes"),
    "batteries": ("home", "en:batteries"), "cigarettes": ("home", "en:cigarettes"),
    # pets
    "cat_food": ("pet", "en:cat-food"), "dog_food": ("pet", "en:dog-food"),
}

# A product in one of these classes may also carry these broader tags (parent categories in the
# Open Food Facts taxonomy: olives are "pickles", ketchup is a "tomato sauce", ...), so they don't
# make it ambiguous. The reverse still holds: a "tomato sauce" that is ketchup is dropped from tomato sauce.
PARENTS = {
    "olives": {"en:pickles"}, "ketchup": {"en:tomato-sauces"}, "instant_noodles": {"en:pastas"},
    "infant_formula": {"en:baby-foods"},
    "dish_soap": {"en:household-cleaning-products"}, "laundry_detergent": {"en:household-cleaning-products"},
}

# Categories the classifier already has (Grocery Store Dataset, Freiburg, beer): used only to drop
# ambiguous products above, nothing is downloaded for them here.
EXISTING = ["en:beers", "en:fruit-juices", "en:milks", "en:yogurts", "en:sour-creams", "en:sodas", "en:waters",
            "en:coffees", "en:teas", "en:chocolates", "en:candies", "en:crisps", "en:breakfast-cereals",
            "en:pastas", "en:rices", "en:flours", "en:sugars", "en:vegetable-oils", "en:vinegars", "en:honeys",
            "en:jams", "en:nuts", "en:spices", "en:cakes", "en:tomato-sauces", "en:canned-fishes",
            "en:soy-milks", "en:oat-milks"]


def search_page(source, tag, page):
    if source == "food":
        r = requests.get("https://search.openfoodfacts.org/search", headers=HEADERS, timeout=60, params={
            "q": f'categories_tags:"{tag}"', "page_size": 100, "page": page,
            "fields": "code,image_front_url,categories_tags"})
        r.raise_for_status()
        return r.json().get("hits", [])
    r = requests.get(f"https://world.{SITES[source]}.org/api/v2/search", headers=HEADERS, timeout=60, params={
        "categories_tags": tag, "page_size": 100, "page": page,
        "fields": "code,image_front_url,categories_tags"})
    r.raise_for_status()
    time.sleep(6)  # the v2 search API allows ~10 requests/minute
    return r.json().get("products", [])


def candidates(name, source, tag, pages, meta_dir):
    cache = meta_dir / f"{name}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = []
    for page in range(1, pages + 1):
        for attempt in range(4):
            try:
                hits = search_page(source, tag, page)
                break
            except requests.RequestException:
                time.sleep(15 * (attempt + 1))
        else:
            hits = []
        out += [{"code": h["code"], "url": h["image_front_url"], "tags": h.get("categories_tags") or []}
                for h in hits if h.get("code") and h.get("image_front_url")]
        if len(hits) < 100:
            break
    cache.write_text(json.dumps(out))
    return out


def download(item, dst):
    if dst.exists():
        return True
    try:
        r = requests.get(item["url"], headers=HEADERS, timeout=30)
        r.raise_for_status()
        Image.open(io.BytesIO(r.content)).verify()
    except Exception:
        return False
    dst.write_bytes(r.content)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/off"))
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--min-class", type=int, default=40, help="skip categories with fewer usable products")
    ap.add_argument("--pages", type=int, default=3, help="search pages (100 products each) per category")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*", help="limit to these class names")
    ap.add_argument("--dry-run", action="store_true", help="fetch search results and print counts only")
    args = ap.parse_args()

    meta_dir = args.out / "_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    ours = {tag for _, tag in CLASSES.values()} | set(EXISTING)
    names = args.only or list(CLASSES)
    total = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for name in names:
            source, tag = CLASSES[name]
            items = candidates(name, source, tag, args.pages, meta_dir)
            seen, kept = set(), []
            allowed = {tag} | PARENTS.get(name, set())
            for it in items:
                if it["code"] not in seen and (set(it["tags"]) & ours) - allowed == set():
                    seen.add(it["code"])
                    kept.append(it)
            kept.sort(key=lambda it: hashlib.md5(it["code"].encode()).hexdigest())
            if len(kept) < args.min_class:
                print(f"{name:18s} {len(items):4d} found, {len(kept):4d} unambiguous -> SKIPPED (< {args.min_class})")
                continue
            if args.dry_run:
                print(f"{name:18s} {len(items):4d} found, {len(kept):4d} unambiguous")
                continue
            dst_dir = args.out / name
            dst_dir.mkdir(exist_ok=True)
            # Over-fetch a little: some image URLs are dead.
            want = kept[:int(args.per_class * 1.2)]
            ok = list(pool.map(lambda it: download(it, dst_dir / f"{it['code']}.jpg"), want))
            files = sorted(dst_dir.glob("*.jpg"))
            keep = {f"{it['code']}.jpg" for it, good in zip(want, ok) if good}
            keep = set(sorted(keep, key=lambda f: hashlib.md5(f[:-4].encode()).hexdigest())[:args.per_class])
            for f in files:
                if f.name not in keep:
                    f.unlink()
            total += len(keep)
            print(f"{name:18s} {len(items):4d} found, {len(kept):4d} unambiguous, {len(keep):4d} saved", flush=True)
    if not args.dry_run:
        print(f"\n{total} images in {len(names)} categories -> {args.out}")


if __name__ == "__main__":
    main()
