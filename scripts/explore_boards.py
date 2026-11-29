"""Explore candidate board layouts and their exact Pareto frontiers."""
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from relieffolio.frame import Frame, Scene
from PIL import Image
import numpy as np

from relieffolio import tactile

OFFWHITE = (242, 238, 226)
RELIEF = (58, 58, 62)
COLOURS = [(214, 58, 52), (62, 112, 214), (70, 176, 86), (226, 176, 44),
           (178, 78, 202), (48, 190, 196)]
CELL = GRID = 8


def build(contact_cells, relief_cells, path):
    board = np.zeros((GRID * CELL, GRID * CELL, 3), dtype=np.uint8)
    board[:] = OFFWHITE
    for r, c in relief_cells:
        board[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = RELIEF
    for (r, c), colour in zip(contact_cells, COLOURS):
        board[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = colour
    Image.fromarray(board).save(path, format="PNG")
    img = board
    scene = Scene.read({"name": "b", "orientation": "upright", "light_mode": "reflected",
                        "specimen_kind": "relief-stock", "specimen_part": "whole-specimen",
                        "mm_per_pixel": .5})
    return Frame(img, np.ones(img.shape[:2], bool), scene)


def analyse(frame, cap=10):
    board, relief, contacts = tactile.decode_board(frame, {"cell_px": 8})
    pc = tactile.build_candidates(board, contacts, relief, cap)
    frontier, nodes = tactile.search_frontier(pc, 5_000_000)
    return [(a, b) for a, b, _ in frontier], nodes


# Layout A: contacts clustered, relief blocking the convenient rows/columns.
contact_a = [(2, 0), (2, 7), (5, 0), (5, 7), (0, 4), (7, 3)]
relief_a = [
    (2, 3), (2, 4), (5, 3), (5, 4),      # same-row runs between contact columns
    (3, 4), (4, 4), (6, 3),               # vertical columns under top/bottom contacts
    (0, 1), (7, 6), (1, 0), (4, 7),
]
frame_a = build(contact_a, relief_a, "/tmp/tactile_data/board_a.png")
front_a, nodes_a = analyse(frame_a)
print("A frontier", front_a, "nodes", nodes_a)

# Layout B: a denser middle band of relief.
contact_b = [(1, 1), (1, 6), (6, 1), (6, 6), (3, 3), (4, 4)]
relief_b = [(r, c) for r in range(8) for c in range(8)
            if (r in (2, 5) and c not in (1, 6)) or (r in (3, 4) and c in (2, 5))]
relief_b = [cell for cell in relief_b if cell not in contact_b]
frame_b = build(contact_b, relief_b, "/tmp/tactile_data/board_b.png")
front_b, nodes_b = analyse(frame_b)
print("B relief count", len(relief_b), "frontier", front_b, "nodes", nodes_b)

# Layout C: checker-ish relief, contacts on the perimeter.
contact_c = [(0, 0), (0, 7), (7, 0), (7, 7), (3, 0), (4, 7)]
relief_c = [(r, c) for r in range(8) for c in range(8)
            if (r + c) % 2 == 0 and (r, c) not in contact_c]
frame_c = build(contact_c, relief_c, "/tmp/tactile_data/board_c.png")
front_c, nodes_c = analyse(frame_c)
print("C relief count", len(relief_c), "frontier", front_c, "nodes", nodes_c)
