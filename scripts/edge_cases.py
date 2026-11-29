"""Edge-case guards for the tactile board module."""
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from relieffolio.frame import Frame, Scene
from relieffolio import tactile
from relieffolio.values import InputError

OFFWHITE = (242, 238, 226)
RELIEF = (58, 58, 62)


def scene():
    return Scene.read({"name": "edge", "orientation": "upright", "light_mode": "reflected",
                       "specimen_kind": "relief-stock", "specimen_part": "whole-specimen",
                       "mm_per_pixel": 0.5})


def frame_from(board_rgb, valid=None):
    rgb = np.repeat(np.repeat(board_rgb, 8, axis=0), 8, axis=1).astype(np.uint8)
    keep = np.ones(rgb.shape[:2], bool) if valid is None else np.repeat(np.repeat(valid, 8, axis=0), 8, axis=1)
    return Frame(rgb, keep, scene())


def expect_error(label, fn, fragment):
    try:
        fn()
    except InputError as exc:
        assert fragment in str(exc), f"{label}: got {exc}"
        print("ok -", label, "->", exc)
        return
    raise AssertionError(label + " did not raise")


# duplicate contact colour
dup = np.full((4, 4, 3), OFFWHITE)
dup[0, 0] = (214, 58, 52)
dup[3, 3] = (214, 58, 52)
f = frame_from(dup)
expect_error("duplicate colour rejected",
             lambda: tactile.tactile_ledger(f, {"cell_px": 8}),
             "may appear once only")

# no contacts
blank = np.full((4, 4, 3), OFFWHITE)
f = frame_from(blank)
expect_error("board without contacts rejected",
             lambda: tactile.tactile_ledger(f, {"cell_px": 8}),
             "coloured contact cells")

# unsupported cell
valid = np.ones((4, 4), bool)
valid[1, 1] = False
f = frame_from(blank, valid)
expect_error("unsupported cell rejected with support guidance",
             lambda: tactile.tactile_ledger(f, {"cell_px": 8}),
             "no measured pixels")

# non-divisible dimensions
odd = np.zeros((30, 32, 3), dtype=np.uint8)
f = Frame(odd, np.ones((30, 32), bool), scene())
expect_error("non-divisible raster rejected",
             lambda: tactile.tactile_ledger(f, {"cell_px": 8}),
             "divide evenly")

# non-flat cell
mixed = np.full((4, 4, 3), OFFWHITE)
mixed[0, 0] = (214, 58, 52)
mixed[3, 3] = (62, 112, 214)
f = frame_from(mixed)
big = f.rgb.copy()
big[:8, :8] = (255, 255, 255)  # split cell (0,0) between red and white: spread 203
big[4:, :4] = (214, 58, 52)
f_bad = Frame(big, f.valid, scene())
expect_error("non-flat cell rejected",
             lambda: tactile.tactile_ledger(f_bad, {"cell_px": 8}),
             "not a single flat colour")

# no legal placement at all: a 2x2 board whose every cell is a contact leaves
# no cell for a two-wide label anywhere.
crowded = np.array([
    [(214, 58, 52), (62, 112, 214)],
    [(70, 176, 86), (226, 176, 44)],
], dtype=np.uint8)
f = frame_from(crowded)
expect_error("board with no legal label placement rejected",
             lambda: tactile.tactile_ledger(f, {"cell_px": 8, "max_lead_cells": 6}),
             "no legal label position")

# search node budget is enforced on a denser board
dense = np.full((6, 6, 3), OFFWHITE)
palette = [(214, 58, 52), (62, 112, 214), (70, 176, 86), (226, 176, 44),
           (178, 78, 202), (48, 190, 196), (230, 120, 60), (120, 80, 200)]
k = 0
for r in range(6):
    for c in range(6):
        if (r + c) % 3 == 0 and k < len(palette):
            dense[r, c] = palette[k]
            k += 1
f_dense = frame_from(dense)
# the smallest allowed beam still returns a legal, feasible placement
narrow, _ = tactile.tactile_ledger(f_dense, {"cell_px": 8, "search_budget": 8})
assert narrow["statistics"]["search_beam_width"] == 8
assert narrow["pareto_frontier"], "the narrowest beam still returns a legal plan"
print("ok - narrowest beam stays bounded and legal")
# beam width outside the validated range is rejected
expect_error("beam width range enforced",
             lambda: tactile.tactile_ledger(f_dense, {"cell_px": 8, "search_budget": 4}),
             "must be within")
# widening the beam cannot shrink the frontier set
wide, _ = tactile.tactile_ledger(f_dense, {"cell_px": 8, "search_budget": 50_000})
narrow_pairs = {(p["line_total_cells"], p["covered_relief_cells"])
                for p in narrow["pareto_frontier"]}
wide_pairs = {(p["line_total_cells"], p["covered_relief_cells"])
              for p in wide["pareto_frontier"]}
assert narrow_pairs <= wide_pairs, (narrow_pairs, wide_pairs)
print("ok - wider beam preserves every narrow-beam plan")

# repeat: mismatched grid rejected
good = np.full((4, 4, 3), OFFWHITE)
good[0, 0] = (214, 58, 52)
good[1, 1] = (62, 112, 214)
f = frame_from(good)
report, _ = tactile.tactile_ledger(f, {"cell_px": 8})
guide = report["guidance"]
other = np.zeros((5, 4, 3), dtype=np.uint8)
f_other = Frame(other, np.ones((5, 4), bool), scene())
expect_error("grid mismatch rejected",
             lambda: tactile.tactile_repeat(f_other, {"tactile_finding": guide}),
             "same original board grid")

# repeat: missing one loose label
expect_error("incomplete loose labels rejected",
             lambda: tactile.tactile_repeat(f, {"tactile_finding": guide,
                                                "loose_labels": guide["adopted_placement"][:1]}),
             "Loose label placements must contain")

print("\nEDGE CASE CHECKS PASSED")
