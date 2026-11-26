"""Convert the PETA pedestrian attribute dataset into Ultralytics classify format.

PETA layout (as distributed):
    PETA dataset/<subset>/archive/<images>
    PETA dataset/<subset>/archive/Label.txt   # "<person_id> attr attr attr ..."

Output, one dataset per attribute task:
    <out>/<task>/{train,val,test}/<class>/<subset>_<image>

Train a task with:
    yolo classify train model=yolo11n-cls.pt data=<out>/gender imgsz=128 device=mps
"""

import argparse
import hashlib
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXTS = {".bmp", ".jpg", ".jpeg", ".png"}

# PETA's five age bins merged into three; the model couldn't separate 46-60 from over60, and under15 is tiny.
AGE_BINS = {
    "personalLess15": "under30",
    "personalLess30": "under30",
    "personalLess45": "30-45",
    "personalLess60": "over45",
    "personalLarger60": "over45",
}

COLORS = ["Black", "Blue", "Brown", "Green", "Grey", "Orange", "Pink", "Purple", "Red", "White", "Yellow"]


def gender(attrs):
    if "personalMale" in attrs:
        return "male"
    if "personalFemale" in attrs:
        return "female"
    return None


def age(attrs):
    hits = [AGE_BINS[a] for a in AGE_BINS if a in attrs]
    return hits[0] if len(hits) == 1 else None


def color(prefix):
    def label(attrs):
        hits = [c.lower() for c in COLORS if f"{prefix}{c}" in attrs]
        # A single-label classifier can't learn "black and white"; skip multi-color people.
        return hits[0] if len(hits) == 1 else None

    return label


TASKS = {
    "gender": gender,
    "age": age,
    "upper_color": color("upperBody"),
    "lower_color": color("lowerBody"),
}


def read_labels(label_file):
    # Most subsets key labels by person ID ("12 attr ..."); CUHK keys them by filename ("0606.png attr ...").
    labels = {}
    for line in label_file.read_text(errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        key = int(parts[0]) if parts[0].isdigit() else parts[0]
        labels[key] = set(parts[1:])
    return labels


def person_id(image):
    m = re.match(r"(\d+)", image.stem)
    return int(m.group(1)) if m else None


def split_for(key, val_frac, test_frac):
    # Split by person, not by image, so the same person never lands in both train and val.
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000 / 1000
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("peta_root", type=Path, help='path to the "PETA dataset" folder')
    ap.add_argument("--out", type=Path, default=Path("datasets/peta"))
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking (uses ~0.5 GB per task)")
    ap.add_argument("--balance", action="append", default=[], choices=list(TASKS), metavar="TASK",
                    help="oversample rare classes in TASK's train split (repeatable)")
    ap.add_argument("--max-repeat", type=int, default=4, help="cap on how many times one image is repeated")
    ap.add_argument("--merge-rare", action="append", default=[], choices=list(TASKS), metavar="TASK",
                    help="fold TASK's classes with fewer than --min-count train images into 'other' (repeatable)")
    ap.add_argument("--min-count", type=int, default=150)
    args = ap.parse_args()

    label_files = sorted(args.peta_root.glob("*/archive/Label.txt"))
    if not label_files:
        raise SystemExit(f"No */archive/Label.txt found under {args.peta_root}")

    counts = {task: Counter() for task in TASKS}
    skipped = Counter()
    unmatched = 0

    for label_file in label_files:
        subset = label_file.parent.parent.name
        labels = read_labels(label_file)
        images = [p for p in label_file.parent.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        print(f"{subset}: {len(labels)} people, {len(images)} images")

        for image in images:
            if image.name in labels:
                # Per-image labels carry no person ID, so these are split per image.
                attrs, key = labels[image.name], image.name
            else:
                attrs, key = labels.get(person_id(image)), person_id(image)
            if attrs is None:
                unmatched += 1
                continue
            split = split_for(f"{subset}/{key}", args.val, args.test)
            for task, fn in TASKS.items():
                cls = fn(attrs)
                if cls is None:
                    skipped[task] += 1
                    continue
                dst = args.out / task / split / cls / f"{subset}_{image.name}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                if args.copy:
                    shutil.copy2(image, dst)
                else:
                    dst.symlink_to(image.resolve())
                counts[task][(split, cls)] += 1

    print(f"\nImages with no matching Label.txt entry: {unmatched}")
    for task, c in counts.items():
        print(f"\n{task} (skipped {skipped[task]} ambiguous/unlabeled)")
        per_class = defaultdict(dict)
        for (split, cls), n in c.items():
            per_class[cls][split] = n
        for cls in sorted(per_class):
            s = per_class[cls]
            print(f"  {cls:10s} train={s.get('train', 0):5d}  val={s.get('val', 0):4d}  test={s.get('test', 0):4d}")
    for task in args.merge_rare:
        merge_rare(args.out / task, args.min_count)
    for task in args.balance:
        oversample(args.out / task / "train", args.max_repeat)

    print(f"\nWrote datasets to {args.out.resolve()}")


def merge_rare(task_dir, min_count):
    # Too few examples to learn a color on its own, so pool them; decided on train counts, applied to every split.
    train = task_dir / "train"
    rare = [d.name for d in train.iterdir()
            if d.is_dir() and d.name != "other" and sum(1 for _ in d.iterdir()) < min_count]
    if not rare:
        return
    print(f"\nMerging into {task_dir.name}/other (< {min_count} train images): {', '.join(sorted(rare))}")
    for split in ("train", "val", "test"):
        for name in rare:
            src = task_dir / split / name
            if not src.exists():
                continue
            dst = task_dir / split / "other"
            dst.mkdir(exist_ok=True)
            for p in src.iterdir():
                p.rename(dst / p.name)
            src.rmdir()


def oversample(train_dir, max_repeat):
    # Repeat rare-class images (as extra links) so the model can't win by always guessing the biggest class.
    # Only the train split is touched; val/test keep the real class mix.
    class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
    sizes = {d: len([p for p in d.iterdir() if not p.name.startswith("dup")]) for d in class_dirs}
    target = max(sizes.values())
    print(f"\nBalancing {train_dir.parent.name} train split (target {target}, max x{max_repeat}):")
    for d, n in sizes.items():
        for old in d.glob("dup*"):
            old.unlink()
        originals = sorted(p for p in d.iterdir())
        want = min(target, n * max_repeat)
        for i in range(want - n):
            src = originals[i % n]
            dst = d / f"dup{i // n + 1}_{src.name}"
            dst.symlink_to(src.resolve())
        print(f"  {d.name:10s} {n:5d} -> {want:5d}")


if __name__ == "__main__":
    main()
