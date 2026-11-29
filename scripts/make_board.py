"""Generate an 8x8-cell tactile guide board PNG (8 original px per cell).

Board B: six uniquely coloured contacts and a middle relief band that creates
a real line-length vs. relief-cover trade-off (Pareto frontier with three
cost levels).
"""
import sys

import numpy as np
from PIL import Image

OFFWHITE = (242, 238, 226)
RELIEF = (58, 58, 62)
COLOURS = {
    (1, 1): (214, 58, 52),    # red
    (1, 6): (62, 112, 214),   # blue
    (3, 3): (70, 176, 86),    # green
    (4, 4): (226, 176, 44),   # amber
    (6, 1): (178, 78, 202),   # violet
    (6, 6): (48, 190, 196),   # teal
}
CONTACT_CELLS = set(COLOURS)
RELIEF_CELLS = [
    (r, c) for r in range(8) for c in range(8)
    if ((r in (2, 5) and c not in (1, 6)) or (r in (3, 4) and c in (2, 5)))
    and (r, c) not in CONTACT_CELLS
]

CELL = 8
GRID = 8

board = np.zeros((GRID * CELL, GRID * CELL, 3), dtype=np.uint8)
board[:] = OFFWHITE
for r, c in RELIEF_CELLS:
    board[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = RELIEF
for (r, c), colour in COLOURS.items():
    board[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = colour

out = sys.argv[1]
Image.fromarray(board).save(out, format="PNG")
print("wrote", out, board.shape, "relief cells", len(RELIEF_CELLS))
