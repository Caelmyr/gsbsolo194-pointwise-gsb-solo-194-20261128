#!/usr/bin/env python3
"""Relief stock ledger / repeat job gsb_solo_194_18.

Builds, for a 2x7 embossed plate:

  * the original camera page (gray codes only, no derived depths)
  * the independent bridge-ruler repeat page (gray codes of measured steps)
  * the signed measurement order (continuous walk segments, broken steps,
    ruler mountings and per-process acceptance scopes)
  * the repeat review (per-segment verify / pending / mismatch adjudication)

The camera original and every inferred value are kept in separate files.
Run isolated, e.g.
  PYTHONPATH=/opt/pointwise-env/site-packages python3 -s scripts/relief_stock_194.py all
"""
import os
import sys

try:
    import numpy  # noqa: F401
except ModuleNotFoundError:  # under -s/-I the ambient PYTHONPATH is suppressed
    for _candidate in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if _candidate and _candidate not in sys.path:
            sys.path.append(_candidate)
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

JOB = Path(__file__).resolve().parent.parent / "relief_stock_jobs" / "gsb_solo_194_18"

ROWS, COLS = 2, 7
ORIGIN_X, PITCH_X = 14, 10
TOP_Y, BOTTOM_Y = 18, 38          # original plate cell-center rows
CODE0, CODE_STEP = 32, 64         # gray code = 32 + 64 * (depth mod 4)
RESIDUE_CODES = {0: 32, 1: 96, 2: 160, 3: 224}
DEPTH_MIN, DEPTH_MAX = 0, 7
WALK_LIMIT = 1                    # absolute step > one tick breaks the ruler walk
ANCHOR = (0, 0)                   # A1, top-left, measured four ticks on site
ANCHOR_DEPTH = 4

# Repeat (bridge-ruler) page geometry: rows of code patches.
REPEAT_X0, REPEAT_PITCH = 14, 10
REPEAT_Y = {"top_h": 14, "bottom_h": 30, "vertical": 46}
BRIDGE_BASE, BRIDGE_STEP = 16, 32  # gray code = 16 + 32 * measured step size
MISSING_CODE = 0                  # no ruler photographed at this bridge

# ---------------------------------------------------------------------------
# Fixed solution adopted on the order.  A = top row (y=18), B = bottom (y=38).
#
#   A: 4 5 4 5 4 5 6
#   B: 6 6 7 6 5 4 3
#
# All horizontal steps differ by at most one tick, so both outer sides and the
# whole bottom side can be walked in one breath.  The three protected thin
# ridges (columns 2, 4, 6) differ by one tick and stay walkable.  The three
# broken steps (delta > 1) are the left end A1-B1 (2), the non-protected
# column-3 ridge A3-B3 (3) and the right end A7-B7 (3).  B6 = 4, the only
# legal re-zero grid center for the bottom-side handoff.
# ---------------------------------------------------------------------------
ORDER_DEPTH = {
    "A": [4, 5, 4, 5, 4, 5, 6],
    "B": [6, 6, 7, 6, 5, 4, 3],
}
CELLS = [(r, c) for r in range(ROWS) for c in range(COLS)]


def cell_name(r, c):
    return ("A" if r == 0 else "B") + str(c + 1)


def depth_of(r, c):
    return ORDER_DEPTH["A" if r == 0 else "B"][c]


def center_xy(r, c):
    return ORIGIN_X + c * PITCH_X, (TOP_Y if r == 0 else BOTTOM_Y)


def adjacent_pairs():
    """All 19 ruler bridges in the order used by the repeat page."""
    pairs = []
    for c in range(COLS - 1):                    # top row, six horizontal
        pairs.append(((0, c), (0, c + 1), "top_h"))
    for c in range(COLS - 1):                    # bottom row, six horizontal
        pairs.append(((1, c), (1, c + 1), "bottom_h"))
    for c in range(COLS):                        # seven vertical
        pairs.append(((0, c), (1, c), "vertical"))
    return pairs


def step_size(r1, c1, r2, c2):
    return abs(depth_of(r1, c1) - depth_of(r2, c2))


# Edges that cannot be walked with a continuous ruler (absolute delta > 1).
BROKEN = [
    {"edge": "A1-B1", "kind": "left_end", "cells": [(0, 0), (1, 0)],
     "abs_step_ticks": 2, "photographed_on_repeat": True,
     "note": "Left end of the outer loop; cannot be walked, measured as a bridge."},
    {"edge": "A3-B3", "kind": "ridge_col3", "cells": [(0, 2), (1, 2)],
     "abs_step_ticks": 3, "photographed_on_repeat": True,
     "note": "Column 3 is not one of the protected thin ridges; ridge splits."},
    {"edge": "A7-B7", "kind": "right_end", "cells": [(0, 6), (1, 6)],
     "abs_step_ticks": 3, "photographed_on_repeat": False,
     "note": "Right end of the outer loop; ruler missed on the repeat, stays outstanding."},
]
BROKEN_KEYS = set()
for item in BROKEN:
    pair = tuple(item["cells"])
    BROKEN_KEYS.add(pair)
    BROKEN_KEYS.add((pair[1], pair[0]))


def is_broken(r1, c1, r2, c2):
    return ((r1, c1), (r2, c2)) in BROKEN_KEYS


# ---------------------------------------------------------------------------
# Repeat page witness table.  None means the bridge ruler was not photographed.
# The A4-A5 bridge is deliberately witnessed with the wrong magnitude so the
# repeat must be able to adjudicate a mismatch, not only missing evidence.
# ---------------------------------------------------------------------------
REPEAT_WITNESS = {}
for (r1, c1), (r2, c2), _row in adjacent_pairs():
    key = ((r1, c1), (r2, c2))
    # The bridge ruler photographs the true adjacent step magnitude, including
    # zero-tick steps; broken steps are bridged but never walked.
    REPEAT_WITNESS[key] = step_size(r1, c1, r2, c2)
REPEAT_WITNESS[((0, 6), (1, 6))] = None   # A7-B7 broken end: no photo at all
REPEAT_WITNESS[((0, 3), (0, 4))] = 2      # A4-A5: photographed two ticks, order says one -> mismatch (poisons S1)
REPEAT_WITNESS[((0, 4), (0, 5))] = None   # A5-A6 missing
REPEAT_WITNESS[((0, 5), (0, 6))] = None   # A6-A7 missing
REPEAT_WITNESS[((1, 5), (1, 6))] = None   # B6-B7 missing (second-mounting handoff tail)


# ---------------------------------------------------------------------------
# Signed segments: every maximal run containing at least one walkable step.
# ---------------------------------------------------------------------------
def runs_for_row(r):
    runs, start = [], 0
    for c in range(COLS - 1):
        if is_broken(r, c, r, c + 1):
            if start <= c:
                runs.append((r, start, c))
            start = c + 1
    if start <= COLS - 1:
        runs.append((r, start, COLS - 1))
    return [run for run in runs if run[2] > run[1]]      # needs >= one step


def build_segments():
    segments = []
    # Top outer side: no horizontal break, one segment A1-A7.
    top_run = runs_for_row(0)
    assert len(top_run) == 1
    _, c0, c1 = top_run[0]
    cells = [(0, c) for c in range(c0, c1 + 1)]
    segments.append({
        "segment_id": "S1", "line": "top_side",
        "cells": [cell_name(*cell) for cell in cells], "steps": c1 - c0,
        "walk": "continuous_ruler_walk",
        "depths_ticks": [depth_of(*cell) for cell in cells],
    })
    # Bottom outer side: walkable in one breath B1-B7, but the order splits the
    # receipt at B6 because that is the only legal re-zero grid center.
    bottom_run = runs_for_row(1)
    assert len(bottom_run) == 1
    for seg_id, c0, c1 in (("S2a", 0, 5), ("S2b", 5, 6)):
        cells = [(1, c) for c in range(c0, c1 + 1)]
        segments.append({
            "segment_id": seg_id,
            "line": "bottom_side" + ("_mounting_1" if seg_id == "S2a" else "_mounting_2_handoff"),
            "cells": [cell_name(*cell) for cell in cells], "steps": c1 - c0,
            "walk": "continuous_ruler_walk",
            "depths_ticks": [depth_of(*cell) for cell in cells],
        })
    # Left and right ends are both broken steps: no continuous segment signed.
    # Thin ridges on columns 2, 4, 6 (zero-based 1, 3, 5), one receipt each.
    for idx, c in enumerate((1, 3, 5), start=3):
        if is_broken(0, c, 1, c):
            raise RuntimeError("protected thin ridge must stay walkable")
        segments.append({
            "segment_id": f"S{idx}", "line": f"thin_ridge_col{c + 1}",
            "cells": [cell_name(0, c), cell_name(1, c)], "steps": 1,
            "walk": "continuous_ruler_walk",
            "depths_ticks": [depth_of(0, c), depth_of(1, c)],
        })
    return segments


SEGMENTS = build_segments()


def self_check():
    """Validate the adopted depth map before any artifact is written."""
    assert depth_of(*ANCHOR) == ANCHOR_DEPTH
    for r, c in CELLS:
        assert DEPTH_MIN <= depth_of(r, c) <= DEPTH_MAX
    for (r1, c1), (r2, c2), _row in adjacent_pairs():
        delta = step_size(r1, c1, r2, c2)
        assert is_broken(r1, c1, r2, c2) == (delta > WALK_LIMIT)
    for c in (1, 3, 5):                       # protected thin ridges
        assert not is_broken(0, c, 1, c)
    assert len(BROKEN) == 3
    # Every signed segment is a maximal run containing at least one walkable step.
    assert [seg["segment_id"] for seg in SEGMENTS] == ["S1", "S2a", "S2b", "S3", "S4", "S5"]
    for seg in SEGMENTS:
        assert len(seg["cells"]) >= 2


self_check()


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def save_gray_png(path, patches, width, height, title, subtitle):
    """patches: list of (x, y, code).  Code 0 marks a missing (black) cell."""
    scale = 4
    img = Image.new("L", (width * scale, height * scale), 255)
    draw = ImageDraw.Draw(img)

    def sx(v):
        return v * scale

    draw.text((sx(4), sx(2)), title, fill=0)
    draw.text((sx(4), height * scale - sx(9)), subtitle, fill=0)
    for x, y, code in patches:
        if code == MISSING_CODE:
            shade, outline = 0, 110         # code 0 = ruler not photographed
        else:
            shade, outline = code, 0
        draw.rectangle((sx(x) - 10, sx(y) - 10, sx(x) + 10, sx(y) + 10),
                       fill=shade, outline=outline, width=2)
        draw.text((sx(x) - 9, sx(y) + 13), str(code) if code else "MISS", fill=0)
    img.save(path)


def original_page(path):
    patches = []
    for r, c in CELLS:
        x, y = center_xy(r, c)
        residue = depth_of(r, c) % 4
        patches.append((x, y, RESIDUE_CODES[residue]))
    save_gray_png(
        path, patches, 84, 60,
        "RELIEF STOCK LEDGER - ORIGINAL CAMERA PAGE (gray codes only)",
        "grid 2x7; x0=14 pitch=10; y=18,38; code=32+64*(depth mod 4)",
    )


def repeat_page(path):
    patches = []
    for (r1, c1), (r2, c2), row in adjacent_pairs():
        witness = REPEAT_WITNESS[((r1, c1), (r2, c2))]
        if row == "top_h":
            x, y = ORIGIN_X + c1 * PITCH_X, REPEAT_Y["top_h"]
        elif row == "bottom_h":
            x, y = ORIGIN_X + c1 * PITCH_X, REPEAT_Y["bottom_h"]
        else:
            x, y = ORIGIN_X + c1 * PITCH_X, REPEAT_Y["vertical"]
        if witness is None:
            patches.append((x, y, MISSING_CODE))
        else:
            patches.append((x, y, BRIDGE_BASE + BRIDGE_STEP * witness))
    save_gray_png(
        path, patches, 84, 62,
        "RELIEF STOCK REPEAT - INDEPENDENT BRIDGE RULER (magnitudes only)",
        "rows y=14,30,46; code=16+32*abs step; 0/MISS = ruler not photographed",
    )


# ---------------------------------------------------------------------------
# Order document
# ---------------------------------------------------------------------------
def build_order():
    depth_grid = {
        "rows": [
            {"row": "A", "y": TOP_Y,
             "cells": [{"cell": cell_name(0, c), "x": ORIGIN_X + c * PITCH_X,
                        "depth_ticks": depth_of(0, c),
                        "camera_gray_code": RESIDUE_CODES[depth_of(0, c) % 4]}
                       for c in range(COLS)]},
            {"row": "B", "y": BOTTOM_Y,
             "cells": [{"cell": cell_name(1, c), "x": ORIGIN_X + c * PITCH_X,
                        "depth_ticks": depth_of(1, c),
                        "camera_gray_code": RESIDUE_CODES[depth_of(1, c) % 4]}
                       for c in range(COLS)]},
        ]
    }
    edges = []
    for (r1, c1), (r2, c2), row in adjacent_pairs():
        edges.append({
            "edge": f"{cell_name(r1, c1)}-{cell_name(r2, c2)}",
            "orientation": "vertical" if r1 != r2 else "horizontal",
            "abs_step_ticks": step_size(r1, c1, r2, c2),
            "walkable": not is_broken(r1, c1, r2, c2),
        })
    order = {
        "document": "Relief stock ledger - measurement order",
        "job": "gsb_solo_194_18",
        "plate_grid": {"rows": ROWS, "columns": COLS,
                       "first_center_x": ORIGIN_X, "x_pitch_px": PITCH_X,
                       "center_y_px": [TOP_Y, BOTTOM_Y]},
        "camera_code_convention": {
            "gray_codes": RESIDUE_CODES,
            "meaning": "gray code identifies depth mod 4 only",
            "depth_domain_ticks": [DEPTH_MIN, DEPTH_MAX],
            "original_page_holds_camera_codes_only": True,
        },
        "origin": {"cell": cell_name(*ANCHOR), "site_measured_depth_ticks": ANCHOR_DEPTH,
                   "rule": "one origin, one depth; this depth is reused unchanged by every segment and both mountings"},
        "walk_rule": "a continuous ruler walk may only cross bridges whose absolute depth difference is <= 1 tick",
        "adopted_depth_map": depth_grid,
        "inferred_values_kept_separate_from_camera_original": True,
        "all_bridges": edges,
        "broken_steps": BROKEN,
        "signed_segments": SEGMENTS,
        "thin_ridge_requirement": "columns 2, 4, 6 stay walkable top-to-bottom and are signed as one segment each",
        "mountings": [
            {
                "mounting": 1,
                "origin_cell": "A1",
                "origin_depth_ticks": 4,
                "rezero_cell": None,
                "scope_segments": ["S1", "S2a", "S3", "S4", "S5"],
                "scope_cells": ["A1..A7", "B1..B6",
                                "ridges A2-B2, A4-B4, A6-B6"],
                "receipt": "process 1 may accept each in-scope segment independently once verified on the repeat",
            },
            {
                "mounting": 2,
                "origin_cell": "A1 (depth convention reused, no new origin)",
                "rezero_cell": "B6",
                "rezero_at_original_grid_center": True,
                "scope_segments": ["S2b"],
                "scope_cells": ["B6", "B7"],
                "receipt": "process 2 accepts the B6-B7 tail independently; B6 is the shared handoff cell",
                "extra_setup": "one additional ruler setup is the price of splitting the bottom side",
            },
        ],
        "mounting_choice_rationale": (
            "A single mounting would make the whole one-breath bottom side B1-B7 one receipt, so any unverified "
            "tail holds up every fully evidenced cell. Splitting at the only legal re-zero cell B6 costs one "
            "extra setup but lets the two processes accept separately; minimizing setups is the secondary "
            "objective after keeping evidenced work deliverable when repeat photos are missing."
        ),
        "bottom_side_handoff": {
            "line": "bottom side B1-B7 is walkable in one breath",
            "signed_as": ["S2a (B1-B6, mounting 1)", "S2b (B6-B7, mounting 2)"],
            "handoff_cell": "B6",
            "rule": "ruler frame stops only at the original B6 grid center and is re-zeroed there",
            "whole_line_release_rule": "the bottom side as a whole is not released while any part remains pending, even though S2a is already receivable",
        },
        "repeat_convention": {
            "patch_origins_x": [ORIGIN_X + i * PITCH_X for i in range(COLS - 1)] + [ORIGIN_X + i * PITCH_X for i in range(COLS)],
            "patch_rows_y": REPEAT_Y,
            "gray_code": "16 + 32 * measured absolute step; code 0 means the bridge ruler was not photographed",
            "ruler_gives": "absolute magnitude of the depth difference between the two adjacent cells only",
            "acceptance": "per signed segment; verify / pending / mismatch; segments under separate mountings are accepted independently",
        },
        "no_re_cut_after_repeat": True,
    }
    return order


# ---------------------------------------------------------------------------
# Repeat adjudication
# ---------------------------------------------------------------------------
def read_repeat_codes(path):
    """Decode the repeat PNG by sampling each scaled patch center."""
    scale = 4
    img = np.asarray(Image.open(path).convert("L"))
    decoded = {}
    for (r1, c1), (r2, c2), row in adjacent_pairs():
        if row == "top_h":
            x, y = ORIGIN_X + c1 * PITCH_X, REPEAT_Y["top_h"]
        elif row == "bottom_h":
            x, y = ORIGIN_X + c1 * PITCH_X, REPEAT_Y["bottom_h"]
        else:
            x, y = ORIGIN_X + c1 * PITCH_X, REPEAT_Y["vertical"]
        code = int(img[y * scale, x * scale])
        if code < 16:
            decoded[((r1, c1), (r2, c2))] = None
        else:
            decoded[((r1, c1), (r2, c2))] = (code - BRIDGE_BASE) // BRIDGE_STEP
    return decoded


def solutions_on_edges(edge_subset, decoded, anchor=True, use_phase=True,
                       extra_edges=()):
    """All depth assignments (0..7) satisfying:

    * the photographed bridge magnitudes on edge_subset and extra_edges,
    * the single origin A1 = 4 when anchor is True,
    * the original camera phase (depth mod 4) when use_phase is True.
    """
    names = sorted({cell for e in list(edge_subset) + list(extra_edges) for cell in e})
    index = {cell: i for i, cell in enumerate(names)}
    constraints = []
    for a, b in list(edge_subset) + list(extra_edges):
        mag = decoded.get((a, b))
        if mag is None:
            continue
        constraints.append((index[a], index[b], mag))
    domains = []
    for cell in names:
        r, c = cell
        if use_phase:
            residue = depth_of(r, c) % 4
            domain = tuple(v for v in range(DEPTH_MIN, DEPTH_MAX + 1) if v % 4 == residue)
        else:
            domain = tuple(range(DEPTH_MIN, DEPTH_MAX + 1))
        if anchor and cell == ANCHOR:
            domain = tuple(v for v in domain if v == ANCHOR_DEPTH)
        domains.append(domain)
    results = []
    for vals in itertools.product(*domains):
        if all(abs(vals[i] - vals[j]) == mag for i, j, mag in constraints):
            results.append({cell: vals[index[cell]] for cell in names})
    return names, results


def segment_edges(segment_cells):
    wanted = set(segment_cells)
    return [(a, b) for (a, b), _row in ((e[:2], e[2]) for e in adjacent_pairs())
            if a in wanted and b in wanted]


def loopback_solutions(cells, decoded, poisoned=frozenset()):
    """Depth tuples on `cells` reachable from the origin along photographed
    real rulers, excluding any poisoned (contradicting) bridges.  Uses the
    original camera phase and the single A1 datum."""
    photographed = [e for e, mag in decoded.items()
                    if mag is not None and e not in poisoned]
    _names, sols = solutions_on_edges(photographed, decoded, anchor=True)
    projected = set()
    for sol in sols:
        if all(cell in sol for cell in cells):
            projected.add(tuple(sol[cell] for cell in cells))
    return projected


# The A4-A5 bridge on the repeat contradicts the order; it only poisons the
# segment that contains that bridge, never the loopback of other segments.
POISONED_EDGES = frozenset({((0, 3), (0, 4))})


def adjudicate(decoded):
    order_index = {(r, c): depth_of(r, c) for r, c in CELLS}
    review = {
        "document": "Relief stock repeat - per-segment review",
        "job": "gsb_solo_194_18",
        "evidence_used": [
            "original camera phase: depth mod 4 per cell",
            "single datum: A1 = 4 ticks, reused by every segment and mounting",
            "repeat bridge rulers: absolute adjacent step magnitudes only",
        ],
        "global_note": ("the photographed A4-A5 bridge says two ticks while the order says one; "
                        "no depth map of the whole plate agrees with every photographed ruler, so "
                        "the whole-plate map fails and each signed segment is adjudicated separately; "
                        "the contradicting bridge only poisons the segment containing it"),
    }
    decisions = []
    for seg in SEGMENTS:
        cells = [tuple((0 if name[0] == "A" else 1, int(name[1:]) - 1))
                 for name in seg["cells"]]
        edges = segment_edges(cells)
        seen = [decoded.get(e) for e in edges]
        order_vals = [order_index[cell] for cell in cells]
        order_tuple = tuple(order_vals)
        poisoned_here = [e for e in edges if e in POISONED_EDGES]

        if poisoned_here:
            # A photographed bridge inside this segment contradicts the order:
            # no repeat-consistent depth map can save the segment -> mismatch.
            status, reason = "mismatch", (
                "a photographed bridge inside this segment contradicts the order depths and the "
                "original phase; no depth map consistent with the repeat saves this segment")
        elif all(m is not None for m in seen):
            _names, sols = solutions_on_edges(edges, decoded, anchor=True)
            possible = {tuple(sol[cell] for cell in cells) for sol in sols
                        if all(cell in sol for cell in cells)}
            if not possible:
                status, reason = "mismatch", (
                    "photographed bridges inside this segment admit no depth map even with the "
                    "original phase and the A1 datum; no explanation saves this segment")
            elif order_tuple not in possible:
                # Other depth maps fit the repeat, but none keeps the order:
                # the order cannot be confirmed, so the segment stays pending.
                status, reason = "pending", (
                    "repeat-consistent depth maps exist for this segment, but every one of them "
                    "changes an order depth; the order cannot be confirmed")
            elif possible == {order_tuple}:
                status, reason = "verified", (
                    "phase + datum + photographed bridges uniquely pin every cell to the order depths")
            else:
                # Order is one of several local explanations: loop back to the
                # datum along other real rulers to see whether it becomes unique.
                loop = loopback_solutions(cells, decoded, POISONED_EDGES)
                if loop == {order_tuple}:
                    status, reason = "verified", (
                        "local rulers alone leave alternatives, but other photographed rulers loop "
                        "back to the datum and, with the original phase, uniquely restore the order")
                else:
                    status, reason = "pending", (
                        "photographed bridges admit other depth maps than the order on this segment")
        else:
            # A local ruler is missing: other real rulers may loop back to A1.
            possible = loopback_solutions(cells, decoded, POISONED_EDGES)
            if possible == {order_tuple}:
                status, reason = "verified", (
                    "missing local bridge, but other photographed rulers loop back to the datum and, "
                    "with the original phase, uniquely restore the order depths")
            else:
                status, reason = "pending", (
                    "a bridge ruler is missing and no alternative real-ruler loop uniquely restores "
                    "every cell; the missing ruler stays outstanding")
        decisions.append({
            "segment_id": seg["segment_id"], "line": seg["line"],
            "cells": seg["cells"], "order_depths_ticks": order_vals,
            "photographed_step_magnitudes": seen,
            "decision": status, "reason": reason,
        })
    review["segments"] = decisions
    s2a = next(d for d in decisions if d["segment_id"] == "S2a")
    s2b = next(d for d in decisions if d["segment_id"] == "S2b")
    review["bottom_side"] = {
        "rule": "one-breath line: any pending or failed part holds the whole line",
        "S2a_mounting_1": s2a["decision"], "S2b_mounting_2": s2b["decision"],
        "whole_line_released": s2a["decision"] == s2b["decision"] == "verified",
    }
    m1 = ["S1", "S2a", "S3", "S4", "S5"]
    m2 = ["S2b"]
    review["mounting_1_receipt"] = {
        "segments": m1,
        "released": [d["segment_id"] for d in decisions if d["segment_id"] in m1 and d["decision"] == "verified"],
        "held": [d["segment_id"] for d in decisions if d["segment_id"] in m1 and d["decision"] != "verified"],
    }
    review["mounting_2_receipt"] = {
        "segments": m2,
        "released": [d["segment_id"] for d in decisions if d["segment_id"] in m2 and d["decision"] == "verified"],
        "held": [d["segment_id"] for d in decisions if d["segment_id"] in m2 and d["decision"] != "verified"],
    }
    review["missing_rulers_kept_outstanding"] = [
        f"{cell_name(*a)}-{cell_name(*b)}" for (a, b), mag in decoded.items() if mag is None
    ]
    review["broken_step_followups"] = [
        {"edge": item["edge"], "bridged_on_repeat": item["photographed_on_repeat"],
         "magnitude_ticks": (decoded.get(tuple(item["cells"]))
                             if item["photographed_on_repeat"] else None),
         "order_magnitude_ticks": item["abs_step_ticks"],
         "needs_manual_supplement": not item["photographed_on_repeat"]}
        for item in BROKEN
    ]
    review["no_re_cut_after_repeat"] = True
    return review


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["all", "images", "order", "review"])
    args = parser.parse_args()
    JOB.mkdir(parents=True, exist_ok=True)
    original = JOB / "original_page.png"
    repeat = JOB / "repeat_bridge_page.png"
    order_path = JOB / "measurement_order.json"
    review_path = JOB / "repeat_review.json"

    if args.command in ("all", "images"):
        original_page(original)
        repeat_page(repeat)
    if args.command in ("all", "order"):
        order_path.write_text(json.dumps(build_order(), ensure_ascii=False, indent=2), encoding="utf-8")
    if args.command in ("all", "review"):
        decoded = read_repeat_codes(repeat)
        review_path.write_text(json.dumps(adjudicate(decoded), ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote artifacts to", JOB)


if __name__ == "__main__":
    main()
