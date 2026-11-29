"""Stress test: maximum 12 contacts on the largest 32x32 board."""
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 2)[0])
import numpy as np

from relieffolio.frame import Frame, Scene
from relieffolio import tactile

OFF = (242, 238, 226)
REL = (58, 58, 62)
PALETTE = [(214, 58, 52), (62, 112, 214), (70, 176, 86), (226, 176, 44),
           (178, 78, 202), (48, 190, 196), (230, 120, 60), (120, 80, 200),
           (210, 90, 140), (90, 200, 160), (200, 200, 70), (90, 150, 230)]

for grid in (16, 24, 32):
    board = np.full((grid, grid, 3), OFF)
    placed = []
    k = 0
    # spread contacts far apart
    for i in range(12):
        r = (i * 7 + 3) % grid
        c = (i * 11 + 5) % grid
        while (r, c) in placed:
            c = (c + 1) % grid
        board[r, c] = PALETTE[k]
        placed.append((r, c))
        k += 1
    # sprinkle relief on ~20% of remaining cells
    rng = np.random.default_rng(7)
    for r in range(grid):
        for c in range(grid):
            if (r, c) not in placed and rng.random() < 0.2:
                board[r, c] = REL
    rgb = np.repeat(np.repeat(board, 8, axis=0), 8, axis=1).astype(np.uint8)
    scene = Scene.read({"name": "stress", "orientation": "upright", "light_mode": "reflected",
                        "specimen_kind": "relief-stock", "specimen_part": "whole-specimen",
                        "mm_per_pixel": 0.5})
    frame = Frame(rgb, np.ones(rgb.shape[:2], bool), scene)
    t0 = time.time()
    report, arrays = tactile.tactile_ledger(frame, {"cell_px": 8, "max_lead_cells": 12})
    elapsed = time.time() - t0
    stats = report["statistics"]
    print(f"grid {grid}: contacts {stats['contact_count']} relief {stats['original_relief_cells']} "
          f"plans {stats['pareto_plans']} beam {stats['search_beam_width']} seconds {elapsed:.2f} "
          f"frontier {[(p['line_total_cells'], p['covered_relief_cells']) for p in report['pareto_frontier']]}")
    assert arrays["main"].shape == frame.shape
    assert elapsed < 60, "search too slow at max size"
print("STRESS OK")
