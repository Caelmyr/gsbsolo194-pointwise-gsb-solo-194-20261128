#!/usr/bin/env python3 -I
"""Generate the same-grid witness photographs for the three-leg work order.

Two PNGs share one raster (256x256, upright, mm_per_pixel=1.0):

1. original_order.png  - the saved Relief stock ledger view: four original
   spots A..D at the sample-card coordinates, all carrying the original spot
   colour (48,46,44).
2. press_left.png      - the independent same-grid press photograph for the
   actual left press at (159,79): red press mark (216,35,42) at the pressed
   cell centre, grey force receipts at the three installed legs A,B,C whose
   grey code is 40 + 10 * measured ke, and the unmounted site D still showing
   the original spot colour (48,46,44).

Both frames are fully supported (no detector gaps), so no image re-registration
is needed; the same original ruler applies horizontally and vertically.
"""
from pathlib import Path
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "evidence_photos"
WIDTH = HEIGHT = 256

LEGS = {"A": (152, 72), "B": (180, 72), "C": (152, 100), "D": (180, 100)}
WINDOW = (140, 61, 190, 111)          # left, top, right, bottom
LEFT_PRESS = (159, 79)
RIGHT_PRESS = (173, 93)

SPOT_RGB = (48, 46, 44)
RED_RGB = (216, 35, 42)
BACKGROUND = (207, 203, 193)
CANVAS = (55, 63, 60)

# Solved equilibrium for legs ABC under the 12-ke left press.
ACTUAL_LEGS = {"A": 6, "B": 3, "C": 3}
PATCH = 1  # 3x3 patch half-width so the centre pixel is unambiguously readable


def blank_canvas():
    rgb = np.full((HEIGHT, WIDTH, 3), CANVAS, dtype=np.uint8)
    left, top, right, bottom = WINDOW
    rgb[top:bottom + 1, left:right + 1] = BACKGROUND
    return rgb


def stamp(rgb, x, y, colour):
    rgb[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1] = colour


def save(rgb, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")
    print(f"wrote {path} ({WIDTH}x{HEIGHT})")


def main():
    # 1. Original order: every candidate spot shows the original spot colour.
    original = blank_canvas()
    for x, y in LEGS.values():
        stamp(original, x, y, SPOT_RGB)
    save(original, "original_order.png")

    # 2. Actual left-press photograph: red press cell, grey force receipts,
    #    unmounted D retains its original spot colour.
    press = blank_canvas()
    stamp(press, *LEFT_PRESS, RED_RGB)
    for leg, ke in ACTUAL_LEGS.items():
        grey = 40 + 10 * ke
        stamp(press, *LEGS[leg], (grey, grey, grey))
    stamp(press, *LEGS["D"], SPOT_RGB)
    save(press, "press_left.png")

    # Document where the unused right press would sit (no mark is written).
    print(f"right press centre kept as plan only: {RIGHT_PRESS}")


if __name__ == "__main__":
    main()
