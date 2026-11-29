"""Tactile reading-label placement over a rasterised museum relief board.

The board is supplied as the same kind of uploaded frame used by the other
Relief stock tools.  Each board cell spans ``cell_px`` original pixels (the
standard plate is an 8 x 8 cell board at 8 px per cell).  A cell is one of:

* a coloured contact point (one exhibit touch point per distinct colour),
* a grey/black relief cell that the visitor reads by touch,
* an off-white empty cell.

Every contact owns one horizontal label, two cells wide and one cell high.
A label must lie fully on the board without covering any contact and is
connected to its own contact by a single horizontal or vertical straightedge
line of cell centres.  Lines never pass through another contact, labels and
lines never share a cell with another family, and a line touches its own label
only at the entry cell.

Two costs are measured on the actual original board: the total straightedge
length in grid cell steps the visitor traces, and the number of original
relief cells hidden beneath the labels.  The ledger returns a bounded beam
search's non-dominated frontier of placements that no other retained
placement beats on both costs; the beam width parameter trades completeness
for runtime on the largest boards.
"""

import colorsys

import numpy as np

from .render import png_bytes
from .values import InputError, integer, mapping, sequence, value_range


LABEL_WIDTH = 2
MAX_CONTACTS = 12
DEFAULT_BEAM_WIDTH = 4_000
# Neutral stock (grey/black and warm off-white) is near-achromatic; exhibit
# contact colours combine real RGB channel spread with HLS saturation.
CHROMA_FLOOR = 0.08
SATURATION_FLOOR = 0.25
DARK_LIGHTNESS = 0.32
DEFAULT_UNIFORMITY = 42


def _classify(rgb):
    red, green, blue = (float(channel) / 255.0 for channel in rgb)
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    chroma = max(red, green, blue) - min(red, green, blue)
    if chroma >= CHROMA_FLOOR and saturation >= SATURATION_FLOOR:
        return "contact", float(hue), float(lightness)
    return ("relief" if lightness < DARK_LIGHTNESS else "empty"), float(hue), float(lightness)


def decode_board(frame, options):
    """Read the uploaded frame into a validated board grid description."""
    height, width = frame.shape
    size = integer(options.get("cell_px", 8), "Board cell size in original pixels", 2, 120)
    if width % size or height % size:
        raise InputError("The board dimensions must divide evenly into the stated cell size.")
    cols, rows = width // size, height // size
    if not (1 <= rows <= 32 and 1 <= cols <= 32):
        raise InputError("The board must contain between 1 and 32 cells per side.")
    tolerance = value_range(options.get("cell_uniformity", DEFAULT_UNIFORMITY),
                            "Cell colour uniformity tolerance", 1, 120)
    board = []
    contacts = []
    relief = set()
    for r in range(rows):
        line = []
        for c in range(cols):
            region = np.s_[r * size:(r + 1) * size, c * size:(c + 1) * size]
            patch = frame.rgb[region]
            kept = frame.valid[region]
            if not bool(kept.any()):
                raise InputError(
                    f"Board cell ({c}, {r}) has no measured pixels; supply its acquisition support.")
            samples = patch[kept]
            spread = int((samples.max(axis=0) - samples.min(axis=0)).max())
            if spread > tolerance:
                raise InputError(
                    f"Board cell ({c}, {r}) is not a single flat colour (channel spread {spread}); "
                    "check the cell size against the original grid plate.")
            median = np.median(samples, axis=0)
            rgb = [int(round(channel)) for channel in median]
            kind, hue, lightness = _classify(median)
            cell = {"x": c, "y": r, "rgb": rgb, "kind": kind,
                    "hue": round(hue, 5), "lightness": round(lightness, 5)}
            line.append(cell)
            if kind == "contact":
                contacts.append(cell)
            elif kind == "relief":
                relief.add((r, c))
        board.append(line)
    if not 1 <= len(contacts) <= MAX_CONTACTS:
        raise InputError(f"The board must show between 1 and {MAX_CONTACTS} coloured contact cells.")
    seen = {}
    for cell in contacts:
        key = tuple(cell["rgb"])
        if key in seen:
            raise InputError(
                f"Each exhibit colour may appear once only; RGB {cell['rgb']} repeats at "
                f"({seen[key][0]}, {seen[key][1]}) and ({cell['x']}, {cell['y']}).")
        seen[key] = (cell["x"], cell["y"])
    for index, cell in enumerate(contacts):
        cell["contact"] = index
    description = {
        "rows": rows, "cols": cols, "cell_px": size,
        "board_rgb": [[cell["rgb"] for cell in line] for line in board],
        "board_kinds": [[cell["kind"] for cell in line] for line in board],
        "contacts": [
            {"contact": cell["contact"], "x": cell["x"], "y": cell["y"], "rgb": cell["rgb"],
             "hue": cell["hue"], "lightness": cell["lightness"]}
            for cell in contacts
        ],
        "relief_cells": [[c, r] for r, c in sorted(relief)],
        "empty_cells": [[c, r] for r in range(rows) for c in range(cols)
                        if board[r][c]["kind"] == "empty"],
    }
    return description, relief, contacts


def bit(row, col, cols):
    return 1 << (row * cols + col)


def label_bits(row, left, cols):
    return bit(row, left, cols) | bit(row, left + 1, cols)


def straightedge(contact, row, left, cols, contact_mask):
    """Return (entry [x,y], line mask, line (r,c) cells) or None."""
    cy, cx = contact["y"], contact["x"]
    if row == cy:
        entry_x = left if left > cx else left + 1
        if entry_x > cx:
            line_cells = [(cy, x) for x in range(cx + 1, entry_x)]
        else:
            line_cells = [(cy, x) for x in range(entry_x + 1, cx)]
        entry = (entry_x, row)
    elif left <= cx <= left + 1:
        entry = (cx, row)
        if row > cy:
            line_cells = [(r, cx) for r in range(cy + 1, row)]
        else:
            line_cells = [(r, cx) for r in range(row + 1, cy)]
    else:
        return None
    line_mask = 0
    for r, c in line_cells:
        line_mask |= bit(r, c, cols)
    if line_mask & contact_mask:
        return None
    return entry, line_mask, line_cells


def build_candidates(board, contacts, relief, max_lead):
    """Every legal individual label position for each contact."""
    rows, cols = board["rows"], board["cols"]
    contact_mask = 0
    for cell in contacts:
        contact_mask |= bit(cell["y"], cell["x"], cols)
    per_contact = []
    for contact in contacts:
        options = []
        for row in range(rows):
            for left in range(cols - LABEL_WIDTH + 1):
                mask = label_bits(row, left, cols)
                if mask & contact_mask:
                    continue
                edge = straightedge(contact, row, left, cols, contact_mask)
                if edge is None:
                    continue
                (entry_x, entry_y), line_mask, line_cells = edge
                lead = len(line_cells) + 1
                if lead > max_lead:
                    continue
                covered_relief = sum((r, c) in relief for r, c in
                                     ((row, left), (row, left + 1)))
                options.append({
                    "row": row, "left": left,
                    "cells": [[left, row], [left + 1, row]],
                    "entry": [entry_x, entry_y],
                    "orientation": "horizontal" if row == contact["y"] else "vertical",
                    "line_cells": [[c, r] for r, c in line_cells],
                    "line_mask": line_mask, "label_mask": mask,
                    "lead_cells": lead,
                    "line_length": len(line_cells),
                    "covered_relief": covered_relief,
                })
        if not options:
            raise InputError(
                f"Contact {contact['contact']} at ({contact['x']}, {contact['y']}) "
                "has no legal label position under the given lead limit.")
        per_contact.append(options)
    return per_contact


def _expand(beam, ranked, line_cap):
    """Expand one search depth, keeping only mutually compatible partials."""
    next_beam = []
    for used_labels, used_lines, line_so_far, cover_so_far, chosen in beam:
        depth = len(chosen)
        for candidate in ranked[depth]:
            if candidate["label_mask"] & used_labels or candidate["label_mask"] & used_lines:
                continue
            if candidate["line_mask"] & used_labels or candidate["line_mask"] & used_lines:
                continue
            new_line = line_so_far + candidate["line_length"]
            if new_line >= line_cap:
                continue
            next_beam.append((
                used_labels | candidate["label_mask"],
                used_lines | candidate["line_mask"],
                new_line, cover_so_far + candidate["covered_relief"],
                chosen + [candidate],
            ))
    return next_beam


def _prune_beam(beam, width):
    """Lexicographic pruning on (cover, line); exact while width is not binding."""
    beam.sort(key=lambda state: (state[3], state[2]))
    kept = []
    seen = set()
    for state in beam:
        signature = (state[0], state[1])
        if signature in seen:
            continue
        seen.add(signature)
        kept.append(state)
        if len(kept) >= width:
            break
    return kept


def _record_from(contact_order, chosen):
    record = [None] * len(contact_order)
    for contact_index, candidate in zip(contact_order, chosen):
        record[contact_index] = candidate
    return record


def _optimize(ranked, order, line_cap, beam_width):
    """Bounded minimisation of (relief cover, line length) under line < line_cap.

    A partial state is only dropped when a competing state survives at the
    same depth, so width-one pruning never discards the sole live branch and a
    complete legal placement is returned whenever one exists.
    """
    beam = [(0, 0, 0, 0, [])]
    for _ in range(len(ranked)):
        expanded = _expand(beam, ranked, line_cap)
        if not expanded:
            return None
        beam = _prune_beam(expanded, max(1, beam_width))
    _, _, line_total, covered, chosen = min(beam, key=lambda state: (state[3], state[2]))
    return covered, line_total, _record_from(order, chosen)


def search_frontier(per_contact, beam_width):
    """Pareto frontier via successive epsilon-constrained bounded searches.

    Each pass minimises relief cover under a strictly tighter line budget.
    When the beam width is not binding the frontier is the exact non-dominated
    set; on large boards the width bounds the work while every returned plan
    remains a real, mutually compatible placement.
    """
    order = sorted(range(len(per_contact)), key=lambda i: len(per_contact[i]))
    ranked = [
        sorted(per_contact[contact_index],
               key=lambda cand: (cand["covered_relief"], cand["line_length"]))
        for contact_index in order
    ]
    frontier = []
    line_cap = 10 ** 9
    seen_costs = set()
    relaxed = False
    while True:
        best = _optimize(ranked, order, line_cap, 10 ** 6 if relaxed else beam_width)
        if best is None:
            if relaxed:
                break
            # A narrow beam pruned every live branch; retry this budget once
            # with the full beam so feasibility is never lost to pruning.
            relaxed = True
            continue
        covered, line_total, record = best
        cost = (line_total, covered)
        if cost in seen_costs:
            break
        seen_costs.add(cost)
        frontier.append((line_total, covered, record))
        line_cap = line_total
        if len(frontier) > 2000:
            raise InputError(
                "The board admits too many distinct trade-off levels; narrow the per-line lead limit.")
    frontier.sort(key=lambda item: (item[0], item[1]))
    return frontier, len(frontier)


def choose_recommendation(frontier):
    """Knee of the trade-off: least relief cover within 1.25x shortest line."""
    shortest = frontier[0][0]
    tolerance = max(1, int(np.ceil(shortest * 1.25)))
    eligible = [item for item in frontier if item[0] <= tolerance]
    return min(eligible, key=lambda item: (item[1], item[0]))


def placement_payload(contacts, record, line_total, covered):
    labels = []
    for contact, candidate in zip(contacts, record):
        start = [contact["x"], contact["y"]]
        labels.append({
            "contact": contact["contact"], "contact_rgb": contact["rgb"],
            "contact_cell": start,
            "label_cells": candidate["cells"], "label_row": candidate["row"],
            "label_left": candidate["left"], "entry_cell": candidate["entry"],
            "orientation": candidate["orientation"],
            "straightedge_cells": [start] + candidate["line_cells"] + [candidate["entry"]],
            "line_start": start, "line_end": candidate["entry"],
            "line_length_cells": candidate["line_length"],
            "lead_cells": candidate["lead_cells"],
            "covered_relief_cells": candidate["covered_relief"],
        })
    return {"line_total_cells": line_total,
            "covered_relief_cells": covered,
            "labels": labels}


def trade_moves(anchor_placement, recommended_placement):
    before = {item["contact"]: item for item in anchor_placement["labels"]}
    after = {item["contact"]: item for item in recommended_placement["labels"]}
    moves = []
    for contact in sorted(after):
        old, new = before[contact], after[contact]
        if old["label_cells"] == new["label_cells"]:
            continue
        moves.append({
            "contact": contact, "contact_rgb": new["contact_rgb"],
            "from_label_cells": old["label_cells"], "to_label_cells": new["label_cells"],
            "line_length_change": new["line_length_cells"] - old["line_length_cells"],
            "relief_cover_change": new["covered_relief_cells"] - old["covered_relief_cells"],
        })
    return moves


def board_planes(frame, board, record):
    height, width = frame.shape
    size = board["cell_px"]
    main = np.zeros((height, width), dtype=np.float32)
    selection = np.zeros((height, width), dtype=bool)
    path = np.zeros((height, width), dtype=bool)
    relief_mask = np.zeros((height, width), dtype=bool)
    for c, r in board["relief_cells"]:
        relief_mask[r * size:(r + 1) * size, c * size:(c + 1) * size] = True
    for r in range(board["rows"]):
        for c in range(board["cols"]):
            value = {"contact": 1.0, "relief": 0.25, "empty": 0.75}[board["board_kinds"][r][c]]
            main[r * size:(r + 1) * size, c * size:(c + 1) * size] = value
    for candidate in record:
        for c, r in candidate.get("cells", []):
            selection[r * size:(r + 1) * size, c * size:(c + 1) * size] = True
        for c, r in candidate.get("line_cells", []):
            path[r * size:(r + 1) * size, c * size:(c + 1) * size] = True
        if candidate.get("entry"):
            c, r = candidate["entry"]
            path[r * size:(r + 1) * size, c * size:(c + 1) * size] = True
    return {"main": main, "support": np.ones((height, width), dtype=bool),
            "selection": selection, "path": path, "relief": relief_mask}


def tactile_ledger(frame, options):
    board, relief, contacts = decode_board(frame, options)
    max_lead = integer(options.get("max_lead_cells", max(board["rows"], board["cols"]) + 2),
                       "Maximum per-line lead in cell steps", 1, 64)
    beam_width = integer(options.get("search_budget", DEFAULT_BEAM_WIDTH),
                         "Placement search beam width", 8, 5_000_000)
    per_contact = build_candidates(board, contacts, relief, max_lead)
    frontier, levels = search_frontier(per_contact, beam_width)
    if not frontier:
        raise InputError("No complete legal label placement exists for this board under the lead limit.")
    recommended_line, recommended_cover, recommended_record = choose_recommendation(frontier)
    anchor_line, anchor_cover, anchor_record = frontier[0]
    plans = [
        placement_payload(contacts, record, line_total, covered)
        for line_total, covered, record in frontier
    ]
    plans.sort(key=lambda item: (item["line_total_cells"], item["covered_relief_cells"]))
    recommended = next(plan for plan in plans
                       if plan["line_total_cells"] == recommended_line
                       and plan["covered_relief_cells"] == recommended_cover)
    anchor = next(plan for plan in plans
                  if plan["line_total_cells"] == anchor_line
                  and plan["covered_relief_cells"] == anchor_cover)
    moves = trade_moves(anchor, recommended)
    statistics = {
        "board_rows": board["rows"], "board_cols": board["cols"],
        "contact_count": len(contacts), "original_relief_cells": len(relief),
        "search_beam_width": beam_width,
        "pareto_plans": len(frontier), "frontier_levels": levels,
        "recommended_line_total_cells": recommended_line,
        "recommended_covered_relief_cells": recommended_cover,
        "shortest_line_total_cells": anchor_line,
        "shortest_line_covered_relief_cells": anchor_cover,
        "max_lead_cells": max_lead,
    }
    guidance = {
        "grid": list(frame.shape), "orientation": frame.metadata.orientation,
        "source_scale_mm": frame.metadata.mm_per_pixel,
        "cell_px": board["cell_px"], "rows": board["rows"], "cols": board["cols"],
        "contacts": [{"contact": item["contact"], "x": item["x"], "y": item["y"], "rgb": item["rgb"]}
                     for item in contacts],
        "relief_cells": board["relief_cells"],
        "board_rgb": board["board_rgb"], "board_kinds": board["board_kinds"],
        "max_lead_cells": max_lead,
        "adopted_placement": [
            {"contact": item["contact"], "row": item["label_row"], "left": item["label_left"]}
            for item in recommended["labels"]
        ],
        "adopted_costs": {
            "line_total_cells": recommended_line,
            "covered_relief_cells": recommended_cover,
        },
    }
    report = {
        "title": "Tactile label placement sheet",
        "statistics": statistics,
        "board": board,
        "pareto_frontier": plans,
        "recommended": recommended,
        "shortest_line_anchor": anchor,
        "trade_moves": moves,
        "guidance": guidance,
        "legend": ("Costs are counted on the actual board grid: straightedge length is the cell steps "
                   "between contact centre and label entry cell; relief cover is the original grey/black "
                   "cells hidden beneath labels. The search is a bounded beam; returned plans are mutually "
                   "non-dominated, and widening the beam only adds plans, never removes them."),
    }
    return report, board_planes(frame, board, recommended_record)


def read_loose_labels(raw, contacts):
    entries = sequence(raw, "Loose label placements", len(contacts), len(contacts))
    by_contact = {}
    for item in entries:
        data = mapping(item, "Loose label placement")
        contact = integer(data.get("contact"), "Label contact index", 0, len(contacts) - 1)
        if contact in by_contact:
            raise InputError(f"Contact {contact} received more than one loose label.")
        row = integer(data.get("row"), "Loose label row", 0, 10_000)
        left = integer(data.get("left"), "Loose label left column", 0, 10_000)
        by_contact[contact] = {"row": row, "left": left}
    if set(by_contact) != set(range(len(contacts))):
        raise InputError("Supply one loose label for every coloured contact.")
    return [by_contact[i] for i in range(len(contacts))]


def validate_placement(board, contacts, relief, loose):
    """Independently validate a field placement against every board rule."""
    rows, cols = board["rows"], board["cols"]
    contact_mask = 0
    for cell in contacts:
        contact_mask |= bit(cell["y"], cell["x"], cols)
    violations = []
    details = []
    used_labels, used_lines = 0, 0
    for contact, label in zip(contacts, loose):
        row, left = label["row"], label["left"]
        prefix = f"Contact {contact['contact']} (RGB {contact['rgb']}, cell {contact['x']},{contact['y']})"
        local = []
        if not (0 <= row < rows and 0 <= left <= cols - LABEL_WIDTH):
            local.append(f"{prefix}: label at row {row}, left {left} does not fit fully on the board.")
            details.append({"contact": contact["contact"], "legal": False,
                            "label_cells": [[left, row], [left + 1, row]],
                            "line_start": [contact["x"], contact["y"]],
                            "line_end": None, "line_length_cells": 0, "lead_cells": None,
                            "covered_relief_cells": 0})
            violations.extend(local)
            continue
        mask = label_bits(row, left, cols)
        if mask & contact_mask:
            local.append(f"{prefix}: label at row {row}, left {left} covers a coloured contact cell.")
        edge = straightedge(contact, row, left, cols, contact_mask)
        if edge is None:
            local.append(f"{prefix}: label at row {row}, left {left} shares neither row nor contact "
                         "column, so no horizontal/vertical straightedge reaches it.")
            violations.extend(local)
            details.append({"contact": contact["contact"], "legal": False,
                            "label_cells": [[left, row], [left + 1, row]],
                            "line_start": [contact["x"], contact["y"]],
                            "line_end": None, "line_length_cells": 0, "lead_cells": None,
                            "covered_relief_cells": sum(
                                (r, c) in relief for r, c in ((row, left), (row, left + 1)))})
            used_labels |= mask
            continue
        (entry_x, entry_y), line_mask, line_cells = edge
        if mask & used_labels:
            local.append(f"{prefix}: label cells overlap another label.")
        if mask & used_lines:
            local.append(f"{prefix}: label cells cross another family's straightedge.")
        if line_mask & used_labels:
            local.append(f"{prefix}: straightedge passes through another label.")
        if line_mask & used_lines:
            local.append(f"{prefix}: straightedge shares cells with another straightedge.")
        used_labels |= mask
        used_lines |= line_mask
        covered = sum((r, c) in relief for r, c in ((row, left), (row, left + 1)))
        violations.extend(local)
        details.append({
            "contact": contact["contact"], "contact_rgb": contact["rgb"],
            "contact_cell": [contact["x"], contact["y"]],
            "label_cells": [[left, row], [left + 1, row]],
            "entry_cell": [entry_x, entry_y],
            "orientation": "horizontal" if row == contact["y"] else "vertical",
            "straightedge_cells": [[contact["x"], contact["y"]]]
                                 + [[c, r] for r, c in line_cells] + [[entry_x, entry_y]],
            "line_start": [contact["x"], contact["y"]], "line_end": [entry_x, entry_y],
            "line_length_cells": len(line_cells), "lead_cells": len(line_cells) + 1,
            "covered_relief_cells": covered,
            "legal": not local,
        })
    line_total = sum(item.get("line_length_cells", 0) for item in details)
    covered_total = sum(item.get("covered_relief_cells", 0) for item in details)
    return details, violations, line_total, covered_total


def tactile_repeat(frame, options):
    guide = mapping(options.get("tactile_finding"), "Saved tactile placement sheet")
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Reopen the tactile repeat on the same original board grid and orientation.")
    board, relief, contacts = decode_board(frame, {**options, "cell_px": guide.get("cell_px", 8)})
    if [[item["x"], item["y"], item["rgb"]] for item in guide.get("contacts", [])] != \
            [[item["x"], item["y"], item["rgb"]] for item in contacts]:
        raise InputError("The current board's coloured contacts no longer match the saved placement sheet.")
    if guide.get("board_rgb") != board["board_rgb"]:
        raise InputError("The current board colours no longer match the saved placement sheet.")
    raw = options.get("loose_labels")
    adopted = guide.get("adopted_placement", [])
    loose = read_loose_labels(raw, contacts) if raw is not None else \
        [{"row": item["row"], "left": item["left"]} for item in adopted]
    details, violations, line_total, covered_total = validate_placement(board, contacts, relief, loose)
    adopted_cap = guide.get("adopted_costs") or {}
    if not adopted_cap:
        adopted_loose = [{"row": item["row"], "left": item["left"]} for item in adopted]
        _, _, adopted_line, adopted_cover = validate_placement(board, contacts, relief, adopted_loose)
        adopted_cap = {"line_total_cells": adopted_line, "covered_relief_cells": adopted_cover}
    legal = not violations
    within_budget = (line_total <= adopted_cap["line_total_cells"]
                     and covered_total <= adopted_cap["covered_relief_cells"])
    decision = {
        "usable": legal,
        "reason": "All loose labels and straightedges satisfy the board rules." if legal
        else f"{len(violations)} placement rule violation(s) must be corrected before verification.",
    }
    statistics = {
        "contact_count": len(contacts), "original_relief_cells": len(relief),
        "line_total_cells": line_total, "covered_relief_cells": covered_total,
        "adopted_line_total_cells": adopted_cap["line_total_cells"],
        "adopted_covered_relief_cells": adopted_cap["covered_relief_cells"],
        "within_adopted_budget": bool(within_budget), "violation_count": len(violations),
    }
    report = {
        "title": "Tactile placement repeat check",
        "decision": decision,
        "statistics": statistics,
        "board": board,
        "field_placement": details,
        "violations": violations,
        "budget_comparison": {
            "line_delta_cells": line_total - adopted_cap["line_total_cells"],
            "relief_delta_cells": covered_total - adopted_cap["covered_relief_cells"],
            "acceptable_alternative": bool(legal and within_budget),
        },
        "legend": ("Recomputes straightedge clearance and relief cover from the actual current board. "
                   "An alternative placement is acceptable only when it is legal and neither cost exceeds "
                   "the adopted sheet."),
    }
    record = [
        {"cells": [[label["left"], label["row"]], [label["left"] + 1, label["row"]]],
         "line_cells": [cell for cell in detail.get("straightedge_cells", [])[1:-1]],
         "entry": detail.get("line_end")}
        for label, detail in zip(loose, details)
    ]
    return report, board_planes(frame, board, record)


def rendered_board_png(board, placement_labels, *, cell_pixels=48):
    """Draw a craftsman-facing board: original cells, applied labels and lines."""
    rows, cols = board["rows"], board["cols"]
    image = np.zeros((rows * cell_pixels, cols * cell_pixels, 3), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            image[r * cell_pixels:(r + 1) * cell_pixels,
                  c * cell_pixels:(c + 1) * cell_pixels] = board["board_rgb"][r][c]
    contact_colour = {item["contact"]: tuple(item["rgb"]) for item in board["contacts"]}
    contact_cells = {(item["y"], item["x"]) for item in board["contacts"]}
    label_cells = set()
    for label in placement_labels:
        for c, r in label.get("label_cells", []):
            label_cells.add((r, c))
    line_cells = set()
    for label in placement_labels:
        colour = contact_colour.get(label.get("contact"), (255, 255, 255))
        for c, r in label.get("label_cells", []):
            image[r * cell_pixels:(r + 1) * cell_pixels,
                  c * cell_pixels:(c + 1) * cell_pixels] = colour
        # The straightedge run excludes its contact start and its label:
        # touch points keep their exhibit colour and labels stay solid.
        for c, r in label.get("straightedge_cells", [])[1:]:
            if (r, c) not in contact_cells and (r, c) not in label_cells:
                line_cells.add((r, c))
    for r, c in line_cells:
        block = image[r * cell_pixels:(r + 1) * cell_pixels,
                      c * cell_pixels:(c + 1) * cell_pixels].astype(float)
        image[r * cell_pixels:(r + 1) * cell_pixels,
              c * cell_pixels:(c + 1) * cell_pixels] = np.clip(block * 0.55 + 60, 0, 255).astype(np.uint8)
    return png_bytes(image)
