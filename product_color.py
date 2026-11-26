"""Name the dominant colors of a product crop, using the same 11 color names as the PETA models.

No grocery dataset labels color (and packaging is multi-colored anyway), so this is a rule on HSV
pixels rather than a trained model: each pixel gets a color name, and colors covering at least
--min-share of the crop are reported, biggest first.

    python product_color.py some_crop.jpg
"""

import sys

import cv2
import numpy as np

COLORS = ["black", "blue", "brown", "green", "grey", "orange", "pink", "purple", "red", "white", "yellow"]
PAD_COLOR = (114, 114, 114)  # pad_dataset.py / camera_demo.py letterbox grey


def pixel_colors(hsv):
    # OpenCV HSV: H 0-179, S and V 0-255. Returns an index into COLORS per pixel.
    h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
    out = np.full(h.shape, COLORS.index("grey"), np.uint8)
    chromatic = (s >= 50) & (v >= 50)
    hue = np.select(
        [(h < 8) | (h >= 170), h < 20, h < 33, h < 85, h < 130, h < 155],
        [COLORS.index(c) for c in ("red", "orange", "yellow", "green", "blue", "purple")],
        COLORS.index("pink"),
    )
    out[chromatic] = hue[chromatic]
    # Dark orange/yellow reads as brown; pale red/purple reads as pink.
    out[chromatic & (h >= 8) & (h < 33) & (v < 150)] = COLORS.index("brown")
    out[chromatic & ((h < 8) | (h >= 130)) & (s < 140) & (v >= 180)] = COLORS.index("pink")
    out[~chromatic & (v >= 200)] = COLORS.index("white")
    out[v < 50] = COLORS.index("black")
    return out


def dominant_colors(crop, min_share=0.15, top=2):
    """crop: BGR image (as from OpenCV). Returns [(color, share)] biggest first."""
    if crop.size == 0:
        return []
    small = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    # Drop a 10% border: detector boxes include a bit of shelf / background around the product.
    small = small[6:-6, 6:-6]
    keep = np.any(small != PAD_COLOR, axis=-1)
    labels = pixel_colors(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))[keep]
    if labels.size == 0:
        return []
    shares = np.bincount(labels, minlength=len(COLORS)) / labels.size
    order = np.argsort(-shares)
    return [(COLORS[i], float(shares[i])) for i in order[:top] if shares[i] >= min_share]


if __name__ == "__main__":
    for path in sys.argv[1:]:
        im = cv2.imread(path)
        if im is None:
            print(f"{path}: unreadable")
            continue
        colors = dominant_colors(im)
        print(f"{path}: " + ", ".join(f"{c} {s:.0%}" for c, s in colors))
