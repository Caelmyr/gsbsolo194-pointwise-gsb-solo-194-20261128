"""Planning and relocating an unnumbered relief-stock registration spot plate.

The plate presses identical small round marks onto integer pixel-grid centres.
A return photograph is only translated by whole pixels and rotated in multiples
of 90 degrees, never mirrored.  Any single plate mark may be missing on the
return and at most one indistinguishable ink blot may be added.  The geometry in
this module decides which subset of the measured native stock marks gives a
unique register and where a return plate actually lies.
"""
from itertools import combinations

import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .cover import summaries
from .spatial import polygon_mask
from .values import InputError, integer, value_range


MAX_PLATE_MARKS = 6
# A different placement must leave at least this many plate marks unmatched on
# each side.  With one missing mark and one blot allowed, two placements that
# disagree on only one or two marks each can both explain the same return dots
# (each then sees one missing mark and one blot); a three-mark disagreement
# cannot, so three is the smallest unambiguous register margin.
UNIQUENESS_MARGIN = 3

# Rotation matrices acting on (x, y) pixel-centre coordinates.
ROTATIONS = (
    ("upright", np.array([[1, 0], [0, 1]], dtype=int)),
    ("turn-right", np.array([[0, -1], [1, 0]], dtype=int)),
    ("turn-down", np.array([[-1, 0], [0, -1]], dtype=int)),
    ("turn-left", np.array([[0, 1], [-1, 0]], dtype=int)),
)


def _integer_centres(components, label_text, *, snap):
    """Read measured component centres as integer pixel-grid centres.

    Planning inputs are guaranteed to sit on grid centres, so non-integer
    originals are rejected.  Return-photo centroids can drift by a fraction of a
    pixel (partial ink, edge wear) even though every genuine mark is stamped on
    an integer centre; those are snapped back while staying within one half
    pixel of the grid point.
    """
    centres = []
    for item in components:
        cx, cy = item["centre"]
        gx, gy = round(cx), round(cy)
        if not snap and (cx != gx or cy != gy):
            raise InputError(f"{label_text} centres must lie on integer pixel grid centres.")
        if snap and max(abs(cx - gx), abs(cy - gy)) > 0.5:
            raise InputError(f"{label_text} centre ({cx:g}, {cy:g}) is not within one half pixel of a grid centre.")
        centres.append((int(gx), int(gy)))
    if len(set(centres)) != len(centres):
        raise InputError(f"Two {label_text} centres resolve to the same pixel grid point.")
    return centres


def window_from_outline(frame, outline):
    mask = polygon_mask(np.asarray(outline, dtype=float), frame.shape)
    if not mask.any():
        raise InputError("The saved native mark window contains no pixel centres.")
    rows, cols = np.nonzero(mask)
    return [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())], mask


def _axis_box(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _translation_span(rotated_box, frame_shape):
    """Whole-pixel translations keeping the rotated window inside the frame."""
    height, width = frame_shape
    r_left, r_top, r_right, r_bottom = rotated_box
    return (
        range(-r_left, width - 1 - r_right),
        range(-r_top, height - 1 - r_bottom),
    )


def _rotated_window_box(window, matrix):
    left, top, right, bottom = window
    corners = [tuple(matrix @ np.array(corner))
               for corner in ((left, top), (right, top), (right, bottom), (left, bottom))]
    return _axis_box(corners), corners


def orientation_margins(sites, window, frame_shape):
    """Minimum unmatched-mark count for every rotation, including identity."""
    margins = {}
    for name, matrix in ROTATIONS:
        rotated = [tuple(matrix @ np.array(site)) for site in sites]
        box, _ = _rotated_window_box(window, matrix)
        dx_range, dy_range = _translation_span(box, frame_shape)
        original = set(sites)
        identity = int(np.array_equal(matrix, ROTATIONS[0][1]))
        best = len(sites)
        for dx in dx_range:
            for dy in dy_range:
                if identity and dx == 0 and dy == 0:
                    continue
                moved = {(x + dx, y + dy) for x, y in rotated}
                best = min(best, len(sites) - len(moved & original))
        margins[name] = best
    return margins


def _pareto_front(rows):
    """One representative per non-dominated (footprint, margin) trade-off."""
    front = []
    for candidate in rows:
        dominated = any(
            other is not candidate
            and other["footprint_pixels"] <= candidate["footprint_pixels"]
            and other["margin"] >= candidate["margin"]
            and (
                other["footprint_pixels"] < candidate["footprint_pixels"]
                or other["margin"] > candidate["margin"]
            )
            for other in rows
        )
        if dominated:
            continue
        if any(
            item["footprint_pixels"] == candidate["footprint_pixels"]
            and item["margin"] == candidate["margin"]
            for item in front
        ):
            continue
        front.append(candidate)
    return front


def choose_plate(frame, source_report):
    """Pick a Pareto-sound plate subset from a saved native stock mark report."""
    components = source_report.get("components")
    if not isinstance(components, list) or not components:
        raise InputError("The saved native relief stock marks report lists no measured marks.")
    if not 4 <= len(components) <= 8:
        raise InputError("The fixture window needs four to eight native candidate marks.")
    outline = source_report.get("annotation")
    window, window_mask = window_from_outline(frame, outline)
    centres = _integer_centres(components, "Native stock mark", snap=False)
    for index, (x, y) in enumerate(centres):
        if not window_mask[y, x]:
            raise InputError("Every measured native mark centre must lie inside its registration window.")
        integer(components[index].get("samples", 0), "Native mark pixel count", 1, 10_000_000)

    options = []
    for count in range(1, min(MAX_PLATE_MARKS, len(centres)) + 1):
        for subset in combinations(range(len(centres)), count):
            sites = [centres[i] for i in subset]
            margins = orientation_margins(sites, window, frame.shape)
            options.append(
                {
                    "indices": subset,
                    "sites": sites,
                    "mark_count": count,
                    "footprint_pixels": sum(int(components[i]["samples"]) for i in subset),
                    "margin": min(margins.values()),
                    "orientation_margins": margins,
                }
            )
    front = sorted(
        _pareto_front(options),
        key=lambda row: (row["footprint_pixels"], -row["margin"], row["mark_count"], row["sites"]),
    )
    guaranteed = [row for row in front if row["margin"] >= UNIQUENESS_MARGIN]
    if not guaranteed:
        return None, front, centres, components, window, window_mask
    return guaranteed[0], front, centres, components, window, window_mask


def plate_sheet_report(frame, source_report):
    chosen, front, centres, components, window, window_mask = choose_plate(frame, source_report)
    chosen_set = set(chosen["sites"]) if chosen else set()
    component_by_centre = {centre: item for centre, item in zip(centres, components)}
    candidate_rows = [
        {
            "candidate": index + 1,
            "x": x,
            "y": y,
            "measured_pixels": int(component_by_centre[(x, y)]["samples"]),
            "area_mm2": component_by_centre[(x, y)].get("area_mm2"),
            "selected": (x, y) in chosen_set,
        }
        for index, (x, y) in enumerate(centres)
    ]
    front_rows = [
        {
            "mark_count": row["mark_count"],
            "footprint_pixels": row["footprint_pixels"],
            "margin": row["margin"],
            "orientation_margins": row["orientation_margins"],
            "sites": [list(site) for site in row["sites"]],
        }
        for row in front
    ]
    selection = np.zeros(frame.shape, dtype=bool)
    for x, y in chosen_set:
        selection[y, x] = True
    light, _ = luminance_from_frame(frame)
    arrays = {
        "main": np.where(window_mask & frame.valid, light, np.nan),
        "support": window_mask & frame.valid,
        "selection": selection,
        "uncertain": window_mask & ~frame.valid,
    }
    if chosen is None:
        report = {
            "title": "Registration spot plate",
            "annotation": [list(point) for point in np.asarray(source_report["annotation"], dtype=float)],
            "statistics": {
                "candidate_marks": len(centres),
                "plate_guaranteed": 0,
                "largest_margin_available": max(row["margin"] for row in front),
                "required_margin": UNIQUENESS_MARGIN,
            },
            "candidates": candidate_rows,
            "pareto_options": front_rows,
            "decision": {
                "usable": False,
                "reason": "No plate of up to six marks guarantees a unique register within this window; add more candidate marks.",
            },
            "legend": "The available native marks cannot distinguish every whole-pixel translation and 90 degree turn in this window.",
        }
        return report, arrays

    report = {
        "title": "Registration spot plate",
        "annotation": [list(point) for point in np.asarray(source_report["annotation"], dtype=float)],
        "statistics": {
            "candidate_marks": len(centres),
            "plate_marks": chosen["mark_count"],
            "footprint_pixels": chosen["footprint_pixels"],
            "registration_margin": chosen["margin"],
            "required_margin": UNIQUENESS_MARGIN,
            "plate_guaranteed": 1,
        },
        "candidates": candidate_rows,
        "pareto_options": front_rows,
        "selected_sites": [list(site) for site in chosen["sites"]],
        "decision": {
            "usable": True,
            "reason": "Every other in-window placement leaves at least "
            f"{chosen['margin']} plate mark(s) unmatched on each side, so one missing mark and one blot cannot confuse the register.",
        },
        "legend": "Selected native centres cover the least measured stock among plates with this unambiguous register margin.",
        "guidance": {
            "window_xyxy": window,
            "grid": list(frame.shape),
            "orientation": frame.metadata.orientation,
            "scale_mm": frame.metadata.mm_per_pixel,
            "dark_floor": source_report.get("guidance", {}).get("dark_floor"),
            "minimum_pixels": source_report.get("guidance", {}).get("minimum_pixels"),
            "native_centres": [list(centre) for centre in centres],
            "selected_sites": [list(site) for site in chosen["sites"]],
            "footprint_pixels": chosen["footprint_pixels"],
            "registration_margin": chosen["margin"],
        },
    }
    return report, arrays


def detect_dark_centres(frame, dark_floor, minimum_pixels):
    """Detect every dark component across the whole return photograph."""
    lux, valid = luminance_from_frame(frame)
    cutoff = value_range(.23 if dark_floor is None else dark_floor, "Return mark dark limit", 0.0, 1.0)
    threshold = integer(6 if minimum_pixels is None else minimum_pixels, "Return mark minimum pixels", 1, 16000)
    marked = valid & (lux <= cutoff)
    groups, _ = label(marked)
    items = summaries(groups, lux, frame.metadata.mm_per_pixel, threshold, 120)
    centres = _integer_centres(items, "Return mark", snap=True)
    return centres, marked


def _window_is_measured(frame, box):
    left, top, right, bottom = box
    return bool(frame.valid[top : bottom + 1, left : right + 1].all())


def _enumerate_placements(sites, native_centres, observed_set, window, frame):
    """Score every feasible (rotation, whole-pixel translation) placement.

    Native candidate centres that were not put on the plate still carry their
    original dark mark in every photograph, so an observed dot on one of those
    sites is expected stock texture, not an ink blot.  Blots are only dots that
    match neither a mapped plate mark nor any native candidate centre.
    """
    native_set = set(native_centres)
    placements = []
    for name, matrix in ROTATIONS:
        rotated = [tuple(matrix @ np.array(site)) for site in sites]
        rotated_native = [tuple(matrix @ np.array(site)) for site in native_set]
        box, corners = _rotated_window_box(window, matrix)
        dx_range, dy_range = _translation_span(box, frame.shape)
        r_left, r_top, r_right, r_bottom = box
        for dx in dx_range:
            for dy in dy_range:
                moved_box = (r_left + dx, r_top + dy, r_right + dx, r_bottom + dy)
                if not _window_is_measured(frame, moved_box):
                    continue
                moved = [(x + dx, y + dy) for x, y in rotated]
                moved_set = set(moved)
                native_moved = {(x + dx, y + dy) for x, y in rotated_native}
                left, top, right, bottom = moved_box
                in_window = {point for point in observed_set
                             if left <= point[0] <= right and top <= point[1] <= bottom}
                hits = len(moved_set & in_window)
                blots = len(in_window - moved_set - native_moved)
                placements.append(
                    {
                        "orientation": name,
                        "rotation": matrix.tolist(),
                        "translation_xy": [dx, dy],
                        "moved_box": moved_box,
                        "mapped_sites": moved,
                        "window_corners": [[int(x + dx), int(y + dy)] for x, y in corners],
                        "matched_marks": hits,
                        "missing_marks": len(sites) - hits,
                        "extra_blots": blots,
                    }
                )
    return placements


def verify_return(frame, guide):
    if guide.get("grid") != list(frame.shape):
        raise InputError("Photograph the return on the same detector pixel grid as the original window.")
    if guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Photograph the return with the same recorded camera orientation.")
    if abs(float(guide.get("scale_mm", 0)) / frame.metadata.mm_per_pixel - 1) > 0.005:
        raise InputError("Photograph the return at the original pixel scale.")
    window = [int(value) for value in guide["window_xyxy"]]
    sites = [tuple(site) for site in guide["selected_sites"]]
    native_centres = [tuple(centre) for centre in guide["native_centres"]]

    observed = detect_dark_centres(
        frame, guide.get("dark_floor"), guide.get("minimum_pixels")
    )[0]
    observed_set = set(observed)
    placements = _enumerate_placements(sites, native_centres, observed_set, window, frame)
    fully_captured = len(placements) > 0
    viable = [
        row
        for row in placements
        if row["missing_marks"] <= 1 and row["extra_blots"] <= 1
    ]

    light, _ = luminance_from_frame(frame)
    selection = np.zeros(frame.shape, dtype=bool)
    for x, y in observed:
        selection[y, x] = True
    arrays = {
        "main": np.where(frame.valid, light, np.nan),
        "support": frame.valid,
        "selection": selection,
        "uncertain": ~frame.valid,
    }
    base = {
        "window_xyxy": window,
        "observed_centres": [[int(x), int(y)] for x, y in observed],
        "observed_components": len(observed),
        "expected_marks": len(sites),
    }
    if not fully_captured:
        report = {
            "title": "Return plate registration",
            **base,
            "statistics": {"viable_placements": 0, "window_fully_captured": 0},
            "decision": {
                "status": "needs-retake", "usable": False,
                "reason": "No fully measured registration window is present; retake with the complete window in frame.",
            },
            "legend": "A register can only be confirmed when the whole window, under some placement, is measured in the return photograph.",
        }
        return report, arrays
    if not viable:
        report = {
            "title": "Return plate registration",
            **base,
            "statistics": {"viable_placements": 0, "window_fully_captured": 1},
            "decision": {
                "status": "rejected", "usable": False,
                "reason": "No whole-pixel translation and 90 degree turn matches the plate within one missing mark and one blot.",
            },
            "legend": "The return spots are inconsistent with the saved plate under every fully captured placement.",
        }
        return report, arrays
    if len(viable) > 1:
        report = {
            "title": "Return plate registration",
            **base,
            "statistics": {"viable_placements": len(viable), "window_fully_captured": 1},
            "decision": {
                "status": "needs-retake", "usable": False,
                "reason": f"{len(viable)} placements still fit the return spots; another photograph is needed to separate them.",
            },
            "legend": "More than one fully captured placement explains the observed spots, so the register is ambiguous.",
        }
        return report, arrays

    winner = viable[0]
    matrix = np.array(winner["rotation"], dtype=float)
    dx, dy = winner["translation_xy"]
    left, top, right, bottom = window
    native_moved = {tuple(matrix @ np.array(centre) + np.array([dx, dy]))
                    for centre in native_centres}
    # Original window corner mapped into return-photo pixel coordinates.
    origin = matrix @ np.array([left, top]) + np.array([dx, dy])
    axis_x = matrix @ np.array([1, 0])
    axis_y = matrix @ np.array([0, 1])
    matched = [[int(x), int(y)] for x, y in winner["mapped_sites"] if (x, y) in observed_set]
    missing = [[int(x), int(y)] for x, y in winner["mapped_sites"] if (x, y) not in observed_set]
    box_left, box_top, box_right, box_bottom = winner["moved_box"]
    blots = [
        [int(x), int(y)]
        for x, y in sorted(observed_set - set(winner["mapped_sites"]) - native_moved)
        if box_left <= x <= box_right and box_top <= y <= box_bottom
    ]
    report = {
        "title": "Return plate registration",
        **base,
        "statistics": {
            "viable_placements": 1,
            "window_fully_captured": 1,
            "matched_marks": winner["matched_marks"],
            "missing_marks": winner["missing_marks"],
            "extra_blots": winner["extra_blots"],
        },
        "placement": {
            "orientation": winner["orientation"],
            "rotation": winner["rotation"],
            "translation_xy": [dx, dy],
            "window_origin_xy": [int(origin[0]), int(origin[1])],
            "original_x_axis_xy": [int(axis_x[0]), int(axis_x[1])],
            "original_y_axis_xy": [int(axis_y[0]), int(axis_y[1])],
            "window_corners_xy": winner["window_corners"],
            "matched_sites_xy": matched,
            "missing_sites_xy": missing,
            "blot_centres_xy": blots,
        },
        "annotation": winner["window_corners"],
        "decision": {
            "status": "verified", "usable": True,
            "reason": "Exactly one fully captured placement explains the return spots; the original window and axes are located.",
        },
        "legend": "The unnumbered return spots identify one register without manually pairing individual marks.",
    }
    return report, arrays
