"""Relief sample-card selection and one-to-one return matching.

The original photograph is rectified on square grid paper.  Cell centres are
spaced on a regular raster beginning at a supplied first-cell centre, and each
centre is classified against the original dark/light luminance threshold.
Every four-connected cluster of dark cells is one physical embossed sample
piece; pieces whose outline was not read completely wait for a retake and are
never placed on the card.

The retention card is a fixed 3 × 3 single-layer grid.  Pieces may be turned by
a right angle but never flipped, cut, stacked or allowed to overhang.  The
selection first maximises the number of retained originals and, among plans
keeping the same number of pieces, maximises the unused raw-material cells.
Identical shapes from two original locations always count as two pieces.
"""
from itertools import product

import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range

CARD_SIDE = 3
CARD_CELLS = CARD_SIDE * CARD_SIDE
CONNECTIVITY = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def grid_geometry(frame, options):
    height, width = frame.shape
    origin_x = integer(options.get("origin_x", 0), "First cell centre column", 0, width - 1)
    origin_y = integer(options.get("origin_y", 0), "First cell centre row", 0, height - 1)
    spacing = integer(options.get("cell_px", 14), "Grid cell spacing", 1, max(height, width))
    columns = (width - 1 - origin_x) // spacing + 1
    rows = (height - 1 - origin_y) // spacing + 1
    if columns < 1 or rows < 1:
        raise InputError("The first cell centre and spacing do not reach a second grid cell.")
    return origin_x, origin_y, spacing, columns, rows


def read_cell_grid(frame, options):
    """Classify every grid centre and report the actual measured support."""
    origin_x, origin_y, spacing, columns, rows = grid_geometry(frame, options)
    _, region = read_polygon(options.get("points"), frame.shape)
    light, valid = luminance_from_frame(frame)
    cutoff = value_range(options.get("dark_floor", .23), "Original dark/light threshold", 0., 1.)
    xs = origin_x + spacing * np.arange(columns)
    ys = origin_y + spacing * np.arange(rows)
    codes = np.full((rows, columns), "", dtype="<U1")
    readings = []
    for gy, y in enumerate(ys):
        for gx, x in enumerate(xs):
            observed = bool(valid[y, x]) and bool(region[y, x])
            if not observed:
                codes[gy, gx] = "?"
                readings.append({"grid_column": int(gx), "grid_row": int(gy), "original_x": int(x),
                                 "original_y": int(y), "observed": False, "linear_light": None, "dark": None})
                continue
            value = float(light[y, x])
            dark = value <= cutoff
            codes[gy, gx] = "#" if dark else "."
            readings.append({"grid_column": int(gx), "grid_row": int(gy), "original_x": int(x),
                             "original_y": int(y), "observed": True, "linear_light": rounded(value, 7),
                             "dark": bool(dark)})
    return codes, readings, (origin_x, origin_y, spacing, columns, rows), cutoff


def label_outlines(codes):
    """Label dark clusters and attach only directly adjacent unread centres.

    Dark cells are four-connected into physical outlines.  An unread ("?")
    centre is claimed by an outline only when it is four-adjacent to a dark
    cell of that single outline.  Unread cells are never expanded through, so
    an unread band cannot bridge two separate dark clusters.
    """
    rows, columns = codes.shape
    dark = codes == "#"
    clusters, count = label(dark, structure=CONNECTIVITY)
    expanded = clusters.copy()
    contested_labels = set()
    for r, c in np.argwhere(codes == "?"):
        neighbours = set()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < rows and 0 <= cc < columns and dark[rr, cc]:
                neighbours.add(int(clusters[rr, cc]))
        if len(neighbours) == 1:
            expanded[r, c] = next(iter(neighbours))
        elif len(neighbours) > 1:
            contested_labels.update(neighbours)
    return expanded, count, contested_labels


def extract_pieces(codes):
    """Split four-connected dark clusters into complete and incomplete pieces.

    Unread ("?") centres adjacent to dark centres belong to the same physical
    outline, but never connect two separate dark clusters.  Any outline
    containing an unread centre, touching the photographed grid boundary, or
    bordering an unclaimed centre between two outlines waits for a retake.
    """
    rows, columns = codes.shape
    expanded, count, contested_labels = label_outlines(codes)
    pieces = []
    for index in range(1, count + 1):
        members = np.argwhere(expanded == index)
        dark_members = [(int(r), int(c)) for r, c in members if codes[r, c] == "#"]
        if not dark_members:
            continue
        r0, c0 = members.min(axis=0)
        r1, c1 = members.max(axis=0)
        touches_border = r0 == 0 or c0 == 0 or r1 == rows - 1 or c1 == columns - 1
        missing_cells = [[int(c - c0), int(r - r0)]
                         for r, c in members if codes[r, c] == "?"]
        contested = index in contested_labels
        has_missing = bool(missing_cells) or contested
        complete = not touches_border and not has_missing
        shape = sorted((int(r - r0), int(c - c0)) for r, c in dark_members)
        reason = None
        if touches_border:
            reason = "outline reaches the photographed grid edge"
        elif contested:
            reason = "an unread centre sits between two outlines"
        elif missing_cells:
            reason = "an outline cell was not read"
        pieces.append({
            "piece_code": f"P{index:02d}",
            "cells": [[int(c), int(r)] for r, c in dark_members],
            "origin_cell": [int(c0), int(r0)],
            "bounding_box": [int(c0), int(r0), int(c1), int(r1)],
            "cell_count": int(len(dark_members)),
            "shape": shape,
            "missing_cells": missing_cells,
            "complete": bool(complete),
            "incomplete_reason": reason,
        })
    pieces.sort(key=lambda item: (item["origin_cell"][1], item["origin_cell"][0]))
    for order, piece in enumerate(pieces, 1):
        piece["piece_code"] = f"P{order:02d}"
    return pieces


def normalize(shape):
    r0 = min(r for r, _ in shape)
    c0 = min(c for _, c in shape)
    return tuple(sorted((r - r0, c - c0) for r, c in shape))


def rotations(shape):
    """All distinct right-angle orientations; reflection is never used."""
    current = normalize(shape)
    seen = []
    for _ in range(4):
        if current not in seen:
            seen.append(current)
        max_row = max(r for r, _ in current)
        current = normalize([(c, max_row - r) for r, c in current])
    return seen


def placements(piece):
    """Every distinct (orientation, top-left cell) placement on the 3x3 card."""
    options = []
    for turn, shape in enumerate(rotations(piece["shape"])):
        height = max(r for r, _ in shape) + 1
        width = max(c for _, c in shape) + 1
        for top, left in product(range(CARD_SIDE - height + 1), range(CARD_SIDE - width + 1)):
            occupied = frozenset((r + top, c + left) for r, c in shape)
            options.append({"turns": turn, "top": top, "left": left, "cells": occupied})
    return options


def pack_card(pieces):
    """Exact search: most pieces, then most spare card cells, deterministic ties."""
    candidates = [piece for piece in pieces if piece["complete"] and piece["cell_count"] <= CARD_CELLS]
    ordered = sorted(candidates, key=lambda item: (-item["cell_count"], item["piece_code"]))
    options = {piece["piece_code"]: placements(piece) for piece in ordered}
    best = {"key": (-1, -1), "plan": []}

    def search(index, occupied, chosen):
        if index == len(ordered):
            spare = CARD_CELLS - len(occupied)
            key = (len(chosen), spare)
            current_codes = tuple(code for code, _ in chosen)
            if key > best["key"] or (
                key == best["key"] and current_codes < tuple(code for code, _ in best["plan"])
            ):
                best["key"] = key
                best["plan"] = list(chosen)
            return
        piece = ordered[index]
        remaining_sizes = [other["cell_count"] for other in ordered[index:]]
        upper_bound = len(chosen) + len(remaining_sizes)
        if upper_bound < best["key"][0]:
            return
        search(index + 1, occupied, chosen)
        for placement in options[piece["piece_code"]]:
            if occupied.isdisjoint(placement["cells"]):
                chosen.append((piece["piece_code"], placement))
                search(index + 1, occupied | placement["cells"], chosen)
                chosen.pop()

    search(0, frozenset(), [])
    return ordered, best["plan"], best["key"]


def piece_payload(piece):
    return {
        "piece_code": piece["piece_code"], "origin_cell": piece["origin_cell"],
        "bounding_box": piece["bounding_box"], "cells": piece["cells"],
        "cell_count": piece["cell_count"], "complete": piece["complete"],
        "missing_cells": piece["missing_cells"],
        "incomplete_reason": piece["incomplete_reason"],
    }


def sample_ledger(frame, options):
    codes, readings, geometry, cutoff = read_cell_grid(frame, options)
    origin_x, origin_y, spacing, columns, rows = geometry
    pieces = extract_pieces(codes)
    _, plan, _ = pack_card(pieces)
    chosen_codes = {code for code, _ in plan}
    placements_out = []
    card = [["" for _ in range(CARD_SIDE)] for _ in range(CARD_SIDE)]
    for code, placement in plan:
        for r, c in sorted(placement["cells"]):
            card[r][c] = code
        placements_out.append({
            "piece_code": code, "quarter_turns": placement["turns"],
            "card_top": placement["top"], "card_left": placement["left"],
            "card_cells": [[c, r] for r, c in sorted(placement["cells"])],
        })
    complete = [piece for piece in pieces if piece["complete"]]
    incomplete = [piece for piece in pieces if not piece["complete"]]
    selected = [piece_payload(piece) for piece in pieces if piece["piece_code"] in chosen_codes]
    retained_cells = sum(piece["cell_count"] for piece in selected)
    spare = CARD_CELLS - retained_cells
    total_complete_cells = sum(piece["cell_count"] for piece in complete)
    tradeoff = {
        "card_capacity_cells": CARD_CELLS,
        "retained_pieces": len(plan),
        "complete_pieces_available": len(complete),
        "all_complete_pieces_fit": len(plan) == len(complete),
        "spare_raw_cells": spare,
        "retained_raw_cells": retained_cells,
        "complete_raw_cells_left_behind": total_complete_cells - retained_cells,
        "incomplete_pieces_awaiting_retake": len(incomplete),
        "objective_order": ["maximise retained pieces", "maximise spare raw-material cells"],
        "note": ("Piece count is maximised first; raw-material cells are maximised only among plans "
                 "keeping that many pieces, so no piece is dropped merely to save material."),
    }
    statistics = {
        "grid_columns": columns, "grid_rows": rows, "grid_cells": rows * columns,
        "observed_centres": sum(1 for item in readings if item["observed"]),
        "unobserved_centres": sum(1 for item in readings if not item["observed"]),
        "dark_centres": sum(1 for item in readings if item.get("dark")),
        "connected_pieces": len(pieces), "complete_pieces": len(complete),
        "incomplete_pieces": len(incomplete), "retained_pieces": len(plan),
        "retained_raw_cells": retained_cells, "card_capacity_cells": CARD_CELLS,
        "spare_raw_cells": spare,
        "pieces_left_behind": len(complete) - len(plan),
    }
    report = {
        "title": "Relief stock ledger",
        "cell_readings": readings,
        "pieces": [piece_payload(piece) for piece in pieces],
        "incomplete_pieces": [piece_payload(piece) for piece in incomplete],
        "selection": selected,
        "card_layout": card,
        "placements": placements_out,
        "tradeoff": tradeoff,
        "statistics": statistics,
        "guidance": {
            "origin_x": origin_x, "origin_y": origin_y, "cell_px": spacing,
            "grid_columns": columns, "grid_rows": rows,
            "dark_floor": cutoff,
            "grid": list(frame.shape), "orientation": frame.metadata.orientation,
            "source_scale_mm": frame.metadata.mm_per_pixel,
            "selected_codes": sorted(chosen_codes),
            "selected_shapes": {piece["piece_code"]: piece["shape"]
                                for piece in pieces if piece["piece_code"] in chosen_codes},
            "piece_originals": {piece["piece_code"]: {"origin_cell": piece["origin_cell"],
                                                       "cell_count": piece["cell_count"]}
                                for piece in pieces if piece["piece_code"] in chosen_codes},
        },
        "legend": ("Reads grid centres against the original dark threshold, keeps only complete "
                   "four-connected pieces, and packs the 3x3 card maximising pieces then spare cells."),
    }
    support = np.zeros(frame.shape, dtype=bool)
    selection_plane = np.zeros(frame.shape, dtype=bool)
    uncertain = np.zeros(frame.shape, dtype=bool)
    main = np.full(frame.shape, np.nan)
    light, _ = luminance_from_frame(frame)
    for piece in pieces:
        for x, y in piece["cells"]:
            px = origin_x + spacing * x
            py = origin_y + spacing * y
            support[py, px] = True
            main[py, px] = light[py, px]
            if piece["piece_code"] in chosen_codes:
                selection_plane[py, px] = True
            elif not piece["complete"]:
                uncertain[py, px] = True
    arrays = {"main": main, "support": support, "selection": selection_plane,
              "uncertain": uncertain}
    return report, arrays


def return_candidates(codes):
    """Dark clusters on the retake photo, keeping their observed/missing status."""
    rows, columns = codes.shape
    expanded, count, contested_labels = label_outlines(codes)
    found = []
    for index in range(1, count + 1):
        members = np.argwhere(expanded == index)
        dark_members = [(int(r), int(c)) for r, c in members if codes[r, c] == "#"]
        if not dark_members:
            continue
        r0, c0 = members.min(axis=0)
        r1, c1 = members.max(axis=0)
        missing = int(sum(1 for r, c in members if codes[r, c] == "?"))
        if index in contested_labels:
            missing += 1
        shape = sorted((int(r - r0), int(c - c0)) for r, c in dark_members)
        found.append({"return_code": f"R{index:02d}", "shape": normalize(shape),
                      "cells": [[int(c), int(r)] for r, c in dark_members],
                      "origin_cell": [int(c0), int(r0)], "cell_count": int(len(dark_members)),
                      "missing_in_outline": missing,
                      "touches_border": bool(r0 == 0 or c0 == 0 or r1 == rows - 1 or c1 == columns - 1)})
    found.sort(key=lambda item: (item["origin_cell"][1], item["origin_cell"][0]))
    for order, item in enumerate(found, 1):
        item["return_code"] = f"R{order:02d}"
    return found


def match_returns(frame, options):
    guide = options.get("paper_finding")
    if not isinstance(guide, dict):
        raise InputError("Choose the saved relief sample card ledger finding for this return batch.")
    required = ("origin_x", "origin_y", "cell_px", "dark_floor", "grid", "orientation",
                "source_scale_mm", "selected_shapes")
    missing = [key for key in required if key not in guide]
    if missing:
        raise InputError("The saved sample card finding is missing its original grid guidance.")
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Use the same detector raster and orientation as the saved sample card.")
    if abs(float(guide.get("source_scale_mm", 0)) / frame.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the detector spacing of the saved relief stock grid.")
    repeat_options = {
        "origin_x": guide["origin_x"], "origin_y": guide["origin_y"], "cell_px": guide["cell_px"],
        "dark_floor": guide["dark_floor"], "points": options.get("points"),
    }
    codes, readings, _, _ = read_cell_grid(frame, repeat_options)
    returns = return_candidates(codes)
    selected_shapes = guide["selected_shapes"]
    if not isinstance(selected_shapes, dict) or not selected_shapes:
        raise InputError("The saved sample card finding contains no retained pieces to match.")
    selected = sorted(selected_shapes)
    orientations = {code: rotations(shape) for code, shape in selected_shapes.items()}

    def fits(returned, code):
        return any(returned["shape"] == orientation for orientation in orientations[code])

    def subset_match(returned, code):
        target_orientations = orientations[code]
        for orientation in target_orientations:
            target = set(orientation)
            observed = set(returned["shape"])
            if observed <= target and len(observed) >= 1:
                return True
        return False

    exact = {item["return_code"]: [code for code in selected if fits(item, code)] for item in returns}
    loose = {item["return_code"]: [code for code in selected if subset_match(item, code)] for item in returns}

    def perfect_matching(edges):
        """Return a one-to-one assignment of return frames to piece codes."""
        ret_codes = sorted(edges)

        def augment(index, used, assignment):
            if index == len(ret_codes):
                return dict(assignment)
            ret = ret_codes[index]
            for code in edges.get(ret, []):
                if code not in used:
                    assignment[ret] = code
                    found = augment(index + 1, used | {code}, assignment)
                    if found is not None:
                        return found
                    assignment.pop(ret, None)
            return None

        return augment(0, set(), {})

    exact_map = perfect_matching(exact)
    loose_map = perfect_matching(loose)
    mapping = exact_map or loose_map or {}
    matched_codes = set(mapping.values())
    unmatched_returns = [item["return_code"] for item in returns
                         if item["return_code"] not in mapping]
    unaccounted = [code for code in selected if code not in matched_codes]
    ambiguous = any(len(codes_) > 1 for codes_ in exact.values()) or (
        exact_map is None and loose_map is not None)
    has_missing = any(item["missing_in_outline"] or item["touches_border"] for item in returns)

    if exact_map is not None and not unaccounted and not unmatched_returns and not ambiguous and not has_missing:
        status = "verified"
        reason = "Every returned piece matches one saved original exactly, one-to-one."
        mapping = exact_map
    elif loose_map is not None and not unmatched_returns and not unaccounted:
        status = "pending"
        reason = ("Returned outlines rely on missing cells or piece identity is still ambiguous; "
                  "original evidence is needed before verification.")
        mapping = loose_map
    else:
        status = "mismatch"
        reason = ("The actual readings exclude this batch: a returned piece fits no saved original, "
                  "or a saved original is not accounted for.")

    matched_rows = []
    for item in returns:
        code = mapping.get(item["return_code"])
        matched_rows.append({
            "return_code": item["return_code"], "matched_piece_code": code,
            "origin_cell": item["origin_cell"], "cell_count": item["cell_count"],
            "missing_in_outline": item["missing_in_outline"],
            "exact_candidates": exact[item["return_code"]],
            "outline_candidates": loose[item["return_code"]],
            "identity_confirmed": bool(status == "verified" and code is not None),
        })
    statistics = {
        "returned_pieces": len(returns), "saved_pieces": len(selected),
        "one_to_one_matched": len(mapping), "unmatched_returns": len(unmatched_returns),
        "unaccounted_saved_pieces": len(unaccounted),
        "returns_with_missing_outline": sum(1 for item in returns if item["missing_in_outline"]),
    }
    report = {
        "title": "Relief stock repeat", "cell_readings": readings,
        "returns": [{key: item[key] for key in
                     ("return_code", "origin_cell", "cells", "cell_count",
                      "missing_in_outline", "touches_border")} for item in returns],
        "matches": matched_rows,
        "unmatched_returns": unmatched_returns, "unaccounted_saved_pieces": unaccounted,
        "decision": {"status": status, "usable": status != "mismatch", "reason": reason},
        "statistics": statistics,
        "legend": ("Matches each returned frame's actual dark cells one-to-one against the saved "
                   "pieces without substituting one original for another."),
    }
    support = np.zeros(frame.shape, dtype=bool)
    selection_plane = np.zeros(frame.shape, dtype=bool)
    uncertain = np.zeros(frame.shape, dtype=bool)
    main = np.full(frame.shape, np.nan)
    light, _ = luminance_from_frame(frame)
    origin_x, origin_y, spacing = guide["origin_x"], guide["origin_y"], guide["cell_px"]
    for item in returns:
        for x, y in item["cells"]:
            px = origin_x + spacing * x
            py = origin_y + spacing * y
            support[py, px] = True
            main[py, px] = light[py, px]
            if item["return_code"] in mapping:
                (selection_plane if status == "verified" else uncertain)[py, px] = True
            else:
                uncertain[py, px] = True
    arrays = {"main": main, "support": support, "selection": selection_plane, "uncertain": uncertain}
    return report, arrays
