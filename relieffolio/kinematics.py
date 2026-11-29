"""Animated relief replica station: six-plate ring spring rig.

The procedural relief stock ledger photograph encodes a ring of six
vertically moving relief plates.  Row 12/25/38 carry solid black tick
counts for plate mass, centring spring stiffness and neighbour coupling
stiffness.  The copper dots of row 60 bound the integer-millimetre start
positions, and the coloured fingers at row 74 record the red and blue
relief heights the original pattern would like to keep.

A second run of the same real rig is read from quantised needle rows at
0.35 s and 0.80 s.  All mechanics use the calibrated mass and stiffness
units of the card: spring force equals stiffness times relative
displacement and damping is ignored.
"""
from fractions import Fraction
from functools import reduce
from itertools import product
from math import gcd
from collections.abc import Mapping

import numpy as np

from .colour import luminance_from_frame
from .values import InputError, integer, mapping, rounded, value_range


PLATES = 6
FIRST_CENTRE_X = 25
CENTRE_STRIDE = 40
MASS_ROW = 11
CENTRE_ROW = 24
COUPLING_ROW = 37
TICK_SPACING = 2
MAX_TICK_COUNT = 9
COPPER_ROW = 59
COPPER_SEARCH = 14
COPPER_RGB = np.array([184, 115, 51], dtype=float)
COPPER_DISTANCE = 40.0
FINGER_DISTANCE = 45.0
NEEDLE_DISTANCE = 45.0
FINGER_ROW = 73
FINGER_SEARCH = 12
NEEDLE_ROWS = (99, 125)
NEEDLE_TIMES = (0.35, 0.80)
NEEDLE_RGB = np.array([90, 60, 120], dtype=float)
DARK_LUMA = 0.16
TARGET_OMEGA_SQUARED = 9.0
MM_PER_TICK_PIXEL = 0.25          # 4 px = 1 mm for the copper/finger scale
NEEDLE_PIXEL_PER_MM = 8.0         # 2 px = 1/4 mm
NEEDLE_GRID_MM = 0.25
SAMPLE_TOLERANCE = 1e-9


def _centre_x(index):
    return FIRST_CENTRE_X + CENTRE_STRIDE * index


def stiffness_matrix(centring, coupling):
    matrix = np.zeros((PLATES, PLATES), dtype=float)
    for i in range(PLATES):
        matrix[i, i] = centring[i] + coupling[i] + coupling[(i - 1) % PLATES]
        j = (i + 1) % PLATES
        matrix[i, j] -= coupling[i]
        matrix[j, i] -= coupling[i]
    return matrix


def integer_nullspace(matrix):
    """Exact one-dimensional integer null space via rational elimination."""
    size = matrix.shape[0]
    work = [[Fraction(value) for value in row] for row in matrix]
    pivot_row = 0
    pivot_columns = []
    for column in range(size):
        candidates = [r for r in range(pivot_row, size) if work[r][column] != 0]
        if not candidates:
            continue
        work[pivot_row], work[candidates[0]] = work[candidates[0]], work[pivot_row]
        divisor = work[pivot_row][column]
        work[pivot_row] = [value / divisor for value in work[pivot_row]]
        for r in range(size):
            if r != pivot_row and work[r][column] != 0:
                factor = work[r][column]
                work[r] = [a - factor * b for a, b in zip(work[r], work[pivot_row])]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == size:
            break
    free_columns = [column for column in range(size) if column not in pivot_columns]
    if len(free_columns) != 1:
        return None
    free = free_columns[0]
    vector = [Fraction(0)] * size
    vector[free] = Fraction(1)
    for r in range(size - 1, -1, -1):
        pivot = next((column for column in range(size) if work[r][column] != 0), None)
        if pivot is not None:
            vector[pivot] = -sum(work[r][column] * vector[column] for column in range(pivot + 1, size))
    denominators = [value.denominator for value in vector]
    common = reduce(lambda a, b: a * b // gcd(a, b), denominators)
    whole = [value.numerator * (common // value.denominator) for value in vector]
    divisor = reduce(gcd, (abs(value) for value in whole))
    whole = [value // divisor for value in whole]
    if whole[next(i for i, value in enumerate(whole) if value)] < 0:
        whole = [-value for value in whole]
    return np.array(whole, dtype=int)


def modal_table(mass, stiffness):
    mass_matrix = np.diag(mass.astype(float))
    eigenvalues, modes = np.linalg.eig(np.linalg.inv(mass_matrix) @ stiffness)
    order = np.argsort(eigenvalues.real)
    eigenvalues = eigenvalues.real[order]
    modes = modes.real[:, order]
    table = []
    for j in range(PLATES):
        shape = modes[:, j]
        shape = shape / np.sign(shape[np.argmax(np.abs(shape))])
        table.append({
            "mode": j + 1,
            "omega": rounded(float(np.sqrt(eigenvalues[j])), 6),
            "omega_squared": rounded(float(eigenvalues[j]), 6),
            "shape": [rounded(float(value), 6) for value in shape],
        })
    return eigenvalues, modes, table


def _dark_tick_count(rgb, light, x, y):
    height, width = light.shape
    sites = []
    for tick in range(MAX_TICK_COUNT):
        px = x + tick * TICK_SPACING
        if px >= width:
            break
        valid = np.isfinite(light[y, px])
        dark = bool(valid and light[y, px] <= DARK_LUMA)
        sites.append({"x": px, "y": y, "original": bool(valid), "dark": dark})
    observed = [site for site in sites if site["original"]]
    if not observed or not all(site["original"] for site in sites[:max(1, len(observed))]):
        raise InputError("The black tick row is missing original detector pixels.")
    # Ticks are contiguous solid marks; the first light site ends the count.
    count = 0
    for site in sites:
        if not site["original"]:
            break
        if site["dark"]:
            count += 1
        elif count:
            break
    if count == 0:
        raise InputError("A required black tick count on the rig card is absent.")
    return count, sites


def _colour_pixel(rgb, light, column, row, search, target, label, threshold):
    height, width = light.shape
    x0 = max(0, column - search)
    x1 = min(width, column + search + 1)
    y0 = max(0, row - search)
    y1 = min(height, row + search + 1)
    best = None
    for y in range(y0, y1):
        for x in range(x0, x1):
            if not np.isfinite(light[y, x]):
                continue
            distance = float(np.abs(rgb[y, x].astype(float) - target).sum())
            if best is None or distance < best[0]:
                best = (distance, x, y)
    if best is None or best[0] > threshold:
        raise InputError(f"The {label} witness at column {column + 1} is not visible in the original photo.")
    return best[1], best[2]


def _colour_extremes(rgb, light, column, row, search, target, label, threshold):
    height, width = light.shape
    x0 = max(0, column - search)
    x1 = min(width, column + search + 1)
    y0 = max(0, row - search)
    y1 = min(height, row + search + 1)
    matches = []
    for y in range(y0, y1):
        for x in range(x0, x1):
            if not np.isfinite(light[y, x]):
                continue
            distance = float(np.abs(rgb[y, x].astype(float) - target).sum())
            if distance <= threshold:
                matches.append((y, x, distance))
    if len(matches) < 2:
        raise InputError(f"The {label} needs two visible witness dots near column {column + 1}.")
    matches.sort(key=lambda item: (item[0], item[2]))
    upper = (matches[0][1], matches[0][0])
    lower = (matches[-1][1], matches[-1][0])
    return upper, lower


def parse_rig(frame, options=None):
    options = mapping(options or {}, "Rig reading parameters")
    rgb = frame.rgb
    light, valid = luminance_from_frame(frame)
    if not valid.all():
        raise InputError("The procedural rig card needs every detector pixel as original evidence.")
    tick_rows = {
        "mass": integer(options.get("mass_row", MASS_ROW), "Mass tick row", 0, frame.shape[0] - 1),
        "centring": integer(options.get("centring_row", CENTRE_ROW), "Centring spring tick row", 0, frame.shape[0] - 1),
        "coupling": integer(options.get("coupling_row", COUPLING_ROW), "Coupling spring tick row", 0, frame.shape[0] - 1),
    }
    if len(set(tick_rows.values())) != 3:
        raise InputError("Use three separate original black tick rows.")
    first_x = integer(options.get("first_centre_x", FIRST_CENTRE_X), "First plate column centre", 0, frame.shape[1] - 1)
    stride = integer(options.get("centre_stride", CENTRE_STRIDE), "Plate column spacing", 1, frame.shape[1])
    if first_x + (PLATES - 1) * stride >= frame.shape[1]:
        raise InputError("All six plate columns must fit inside the original photo.")
    centres = [first_x + stride * i for i in range(PLATES)]

    readings = {}
    tick_sites = []
    for name, row in tick_rows.items():
        values = []
        for x in centres:
            count, sites = _dark_tick_count(rgb, light, x, row)
            values.append(count)
            tick_sites.extend(sites)
        readings[name] = values
    mass = np.array(readings["mass"], dtype=float)
    centring = np.array(readings["centring"], dtype=float)
    coupling = np.array(readings["coupling"], dtype=float)

    copper_row = integer(options.get("copper_row", COPPER_ROW), "Copper dot row", 0, frame.shape[0] - 1)
    search = integer(options.get("copper_search", COPPER_SEARCH), "Copper dot search radius", 1, 60)
    bounds = []
    copper_points = []
    for i, x in enumerate(centres):
        upper, lower = _colour_extremes(rgb, light, x, copper_row, search, COPPER_RGB, f"copper dot pair {i + 1}",
                                        COPPER_DISTANCE)
        copper_points.extend([upper, lower])
        high_mm = (copper_row - upper[1]) * MM_PER_TICK_PIXEL
        low_mm = (copper_row - lower[1]) * MM_PER_TICK_PIXEL
        high = int(round(high_mm))
        low = int(round(low_mm))
        if abs(high - high_mm) > 0.13 or abs(low - low_mm) > 0.13 or high <= low:
            raise InputError(f"Copper dots for plate {i + 1} must bound whole-millimetre start positions.")
        bounds.append((low, high))

    finger_row = integer(options.get("finger_row", FINGER_ROW), "Coloured finger row", 0, frame.shape[0] - 1)
    finger_search = integer(options.get("finger_search", FINGER_SEARCH), "Coloured finger search radius", 1, 80)
    red_target = np.array([208.0, 52.0, 47.0])
    blue_target = np.array([54.0, 96.0, 178.0])
    red_xy = _colour_pixel(rgb, light, centres[1], finger_row, finger_search, red_target, "red finger", FINGER_DISTANCE)
    blue_xy = _colour_pixel(rgb, light, centres[4], finger_row, finger_search, blue_target, "blue finger", FINGER_DISTANCE)
    red_mm = (finger_row - red_xy[1]) * MM_PER_TICK_PIXEL
    blue_mm = (finger_row - blue_xy[1]) * MM_PER_TICK_PIXEL

    return {
        "centres": centres,
        "mass": mass,
        "centring": centring,
        "coupling": coupling,
        "bounds": bounds,
        "copper_points": copper_points,
        "red": {"column": 2, "x": red_xy[0], "y": red_xy[1], "mm": rounded(red_mm, 4)},
        "blue": {"column": 5, "x": blue_xy[0], "y": blue_xy[1], "mm": rounded(blue_mm, 4)},
        "tick_sites": tick_sites,
        "rows": {**tick_rows, "copper": copper_row, "finger": finger_row},
    }


def single_mode_vector(rig):
    """Primitive integer vector spanning the exact omega = 3 eigenspace."""
    stiffness = stiffness_matrix(rig["centring"], rig["coupling"])
    pencil = stiffness - TARGET_OMEGA_SQUARED * np.diag(rig["mass"])
    if abs(np.linalg.det(pencil)) > 1e-8:
        raise InputError("This rig has no exact 3 rad/s single-frequency eigenmode.")
    vector = integer_nullspace(pencil)
    if vector is None or not vector.any():
        raise InputError("The 3 rad/s eigenspace is not a single usable mode.")
    residual = stiffness @ vector.astype(float) - TARGET_OMEGA_SQUARED * np.diag(rig["mass"]) @ vector.astype(float)
    if np.max(np.abs(residual)) > SAMPLE_TOLERANCE:
        raise InputError("The 3 rad/s mode does not satisfy the calibrated spring equations exactly.")
    return vector


def feasible_single_mode_plans(rig, primitive):
    bounds = rig["bounds"]
    plans = []

    def inside(candidate):
        return all(bounds[i][0] <= candidate[i] <= bounds[i][1] for i in range(PLATES))

    scale = 0
    while True:
        scale += 1
        candidate = primitive * scale
        if np.max(np.abs(candidate)) > max(hi for lo, hi in bounds):
            break
        if inside(candidate):
            plans.append(candidate)
        mirrored = -candidate
        if inside(mirrored) and not any(np.array_equal(mirrored, earlier) for earlier in plans):
            plans.append(mirrored)
    return plans


def choose_start_plan(rig, primitive):
    red_index = rig["red"]["column"] - 1
    blue_index = rig["blue"]["column"] - 1
    red_target = rig["red"]["mm"]
    blue_target = rig["blue"]["mm"]
    options = []
    for plan in feasible_single_mode_plans(rig, primitive):
        red_error = abs(float(plan[red_index]) - red_target)
        blue_error = abs(float(plan[blue_index]) - blue_target)
        options.append({
            "start_mm": [int(v) for v in plan],
            "red_kept_mm": int(plan[red_index]),
            "blue_kept_mm": int(plan[blue_index]),
            "red_error_mm": rounded(red_error, 4),
            "blue_error_mm": rounded(blue_error, 4),
            "total_error_mm": rounded(red_error + blue_error, 4),
            "red_exact": red_error <= 1e-9,
            "blue_exact": blue_error <= 1e-9,
        })
    options.sort(key=lambda item: (
        -(int(item["red_exact"]) + int(item["blue_exact"])),
        item["total_error_mm"],
        item["red_error_mm"],
        item["blue_error_mm"],
        tuple(abs(v) for v in item["start_mm"]),
    ))
    chosen = options[0]
    return chosen, options


def motion_basis(mass, stiffness):
    eigenvalues, modes, table = modal_table(mass, stiffness)
    mass_matrix = np.diag(mass.astype(float))
    gram_diagonal = np.diag(modes.T @ mass_matrix @ modes)
    return eigenvalues, modes, gram_diagonal, table


def displacement_at(mass, stiffness, start, times, basis=None):
    if basis is None:
        eigenvalues, modes, gram_diagonal, _ = motion_basis(mass, stiffness)
    else:
        eigenvalues, modes, gram_diagonal = basis
    amplitudes = (modes.T @ np.diag(mass.astype(float)) @ start.astype(float)) / gram_diagonal
    samples = []
    for t in times:
        samples.append(modes @ (amplitudes * np.cos(np.sqrt(eigenvalues) * t)))
    return np.array(samples)


def half_up_quarter_mm(values):
    """Round to the nearest 1/4 mm grid, exact half cells toward positive."""
    units = np.floor(np.asarray(values, dtype=float) / NEEDLE_GRID_MM + 0.5)
    return units * NEEDLE_GRID_MM


def _needle_tip(rgb, light, column, zero_row, search, target, band):
    height, width = light.shape
    x0 = max(0, column - 3)
    x1 = min(width, column + 4)
    y0 = max(0, max(zero_row - search, band[0]))
    y1 = min(height, min(zero_row + search + 1, band[1]))
    matches = []
    for y in range(y0, y1):
        for x in range(x0, x1):
            if not np.isfinite(light[y, x]):
                continue
            distance = float(np.abs(rgb[y, x].astype(float) - target).sum())
            if distance <= NEEDLE_DISTANCE:
                matches.append((abs(y - zero_row), y, x, distance))
    if not matches:
        raise InputError(f"The needle witness near column {column + 1} is not visible in the original photo.")
    matches.sort(key=lambda item: (-item[0], item[3]))
    _, y, x, _ = matches[0]
    return x, y


def parse_needle_row(frame, row, centres, band):
    light, valid = luminance_from_frame(frame)
    readings = []
    pixels = []
    for x in centres:
        x_px, y_px = _needle_tip(frame.rgb, light, x, row, 24, NEEDLE_RGB, band)
        pixels.append({"x": x_px, "y": y_px, "column_x": x, "row": row})
        offset_px = row - y_px
        mm = offset_px / NEEDLE_PIXEL_PER_MM
        grid = float(half_up_quarter_mm([mm])[0])
        readings.append(grid)
    return np.array(readings), pixels


def needle_intervals(needle_mm):
    needle_mm = np.asarray(needle_mm, dtype=float)
    return needle_mm - NEEDLE_GRID_MM / 2.0, needle_mm + NEEDLE_GRID_MM / 2.0


def replica_start_order(frame, options):
    parameters = mapping(options, "Replica start order parameters")
    rig = parse_rig(frame, parameters)
    primitive = single_mode_vector(rig)
    chosen, alternatives = choose_start_plan(rig, primitive)
    eigenvalues, modes, gram_diagonal, table = motion_basis(rig["mass"], stiffness_matrix(rig["centring"], rig["coupling"]))
    mode_index = int(np.argmin(np.abs(eigenvalues - TARGET_OMEGA_SQUARED)))
    if abs(eigenvalues[mode_index] - TARGET_OMEGA_SQUARED) > 1e-8:
        raise InputError("The calibrated rig does not carry an exact 3 rad/s frequency.")
    start = np.array(chosen["start_mm"], dtype=float)
    # A pure eigenmode displacement released from rest keeps one frequency forever.
    probe_times = np.linspace(0.0, 2.4, 49)
    trajectory = displacement_at(rig["mass"], stiffness_matrix(rig["centring"], rig["coupling"]), start, probe_times,
                                 (eigenvalues, modes, gram_diagonal))
    modal_amplitudes = (modes.T @ np.diag(rig["mass"]) @ start) / gram_diagonal
    inactive = [j + 1 for j, amplitude in enumerate(modal_amplitudes) if abs(amplitude) <= 1e-8]

    selected = np.zeros(frame.shape, dtype=bool)
    for site in rig["tick_sites"]:
        if site["dark"]:
            selected[site["y"], site["x"]] = True
    for x, y in rig["copper_points"]:
        selected[y, x] = True
    red = rig["red"]
    blue = rig["blue"]
    selected[red["y"], red["x"]] = True
    selected[blue["y"], blue["x"]] = True

    report = {
        "title": "Animated relief replica start order",
        "annotation": [[min(rig["centres"]) - 8, 8], [max(rig["centres"]) + 8, 8],
                       [max(rig["centres"]) + 8, 86], [min(rig["centres"]) - 8, 86]],
        "rig": {
            "column_centres_x": rig["centres"],
            "plate_mass": [int(v) for v in rig["mass"]],
            "centring_stiffness": [int(v) for v in rig["centring"]],
            "coupling_stiffness": [int(v) for v in rig["coupling"]],
            "start_bounds_mm": [list(pair) for pair in rig["bounds"]],
        },
        "single_frequency": {
            "omega_rad_s": 3.0,
            "omega_squared": 9.0,
            "primitive_integer_mode": [int(v) for v in primitive],
            "mode_index": mode_index + 1,
            "inactive_modes": inactive,
        },
        "original_relief": {
            "red": {key: red[key] for key in ("column", "x", "y", "mm")},
            "blue": {key: blue[key] for key in ("column", "x", "y", "mm")},
        },
        "feasible_plans": alternatives,
        "selected_plan": chosen,
        "modal_table": table,
        "demonstration": {
            "sample_times_s": [rounded(float(t), 4) for t in probe_times],
            "plate_displacement_mm": [[rounded(float(v), 5) for v in row] for row in trajectory],
        },
        "statistics": {
            "plates": PLATES,
            "feasible_single_mode_plans": len(alternatives),
            "red_exact": bool(chosen["red_exact"]),
            "blue_exact": bool(chosen["blue_exact"]),
            "all_plates_stationary": False,
        },
        "guidance": {
            "grid": list(frame.shape),
            "orientation": frame.metadata.orientation,
            "source_scale_mm": frame.metadata.mm_per_pixel,
            "first_centre_x": rig["centres"][0],
            "centre_stride": CENTRE_STRIDE,
            "rows": rig["rows"],
            "copper_bounds_mm": [list(pair) for pair in rig["bounds"]],
            "selected_start_mm": chosen["start_mm"],
        },
        "legend": "Reads the original rig photo and issues whole-millimetre start positions that move only at 3 rad/s.",
    }
    light, measured = luminance_from_frame(frame)
    arrays = {"main": np.where(measured, light, np.nan), "support": measured, "selection": selected}
    return report, arrays


def _candidate_starts(bounds):
    ranges = [range(lo, hi + 1) for lo, hi in bounds]
    for values in product(*ranges):
        candidate = np.array(values, dtype=float)
        if np.max(np.abs(candidate)) >= 1.0:
            yield candidate


def verify_replica_run(frame, options):
    parameters = mapping(options, "Replica run verification parameters")
    rig = parse_rig(frame, parameters)
    stiffness = stiffness_matrix(rig["centring"], rig["coupling"])
    times = (
        value_range(parameters.get("first_time", NEEDLE_TIMES[0]), "First needle time", 0.0, 60.0),
        value_range(parameters.get("second_time", NEEDLE_TIMES[1]), "Second needle time", 0.0, 60.0),
    )
    if times[1] <= times[0]:
        raise InputError("The second needle reading must be later than the first.")
    row_defaults = parameters.get("needle_rows") or list(NEEDLE_ROWS)
    rows = [integer(value, "Needle reading row", 0, frame.shape[0] - 1) for value in row_defaults]
    if len(rows) != 2 or rows[0] == rows[1]:
        raise InputError("Provide two distinct original needle rows.")
    boundary = (min(rows) + max(rows)) // 2
    bands = {
        min(rows): (0, boundary + 1),
        max(rows): (boundary + 1, frame.shape[0]),
    }
    first_mm, first_pixels = parse_needle_row(frame, rows[0], rig["centres"], bands[rows[0]])
    second_mm, second_pixels = parse_needle_row(frame, rows[1], rig["centres"], bands[rows[1]])
    first_low, first_high = needle_intervals(first_mm)
    second_low, second_high = needle_intervals(second_mm)

    basis = motion_basis(rig["mass"], stiffness)
    eigenvalues, modes, gram_diagonal, table = basis
    matching = []
    for start in _candidate_starts(rig["bounds"]):
        samples = displacement_at(rig["mass"], stiffness, start, times, (eigenvalues, modes, gram_diagonal))
        if (np.all(samples[0] >= first_low - SAMPLE_TOLERANCE)
                and np.all(samples[0] < first_high - SAMPLE_TOLERANCE)
                and np.all(samples[1] >= second_low - SAMPLE_TOLERANCE)
                and np.all(samples[1] < second_high - SAMPLE_TOLERANCE)):
            matching.append(np.rint(start).astype(int))

    first_only = []
    for start in _candidate_starts(rig["bounds"]):
        sample = displacement_at(rig["mass"], stiffness, start, times[:1], (eigenvalues, modes, gram_diagonal))[0]
        if np.all(sample >= first_low - SAMPLE_TOLERANCE) and np.all(sample < first_high - SAMPLE_TOLERANCE):
            first_only.append(np.rint(start).astype(int))
    second_only = []
    for start in _candidate_starts(rig["bounds"]):
        sample = displacement_at(rig["mass"], stiffness, start, times[1:], (eigenvalues, modes, gram_diagonal))[0]
        if np.all(sample >= second_low - SAMPLE_TOLERANCE) and np.all(sample < second_high - SAMPLE_TOLERANCE):
            second_only.append(np.rint(start).astype(int))

    if not first_only or not second_only:
        verdict = "retake"
        reason = "At least one needle row admits no compliant whole-millimetre release of this real rig."
    elif not matching:
        verdict = "reject"
        reason = "The two needle rows cannot belong to the same run: no shared start position explains both."
    elif len(matching) == 1:
        verdict = "accept"
        reason = "One compliant whole-millimetre start position reproduces both needle rows of the same run."
    else:
        verdict = "retake"
        reason = "Several compliant start positions still fit both needle rows; another photograph is needed."

    order_guide = parameters.get("start_order")
    order_check = None
    if isinstance(order_guide, Mapping):
        saved = order_guide.get("selected_start_mm")
        if saved is not None:
            saved_vector = [integer(value, "Saved start position", -12, 12) for value in saved]
            order_check = {
                "saved_start_mm": saved_vector,
                "reproduces_saved_order": any(np.array_equal(saved_vector, candidate) for candidate in matching),
            }
            if verdict == "accept":
                order_check["matches_reconstructed_start"] = np.array_equal(saved_vector, matching[0])

    reconstructed = [int(v) for v in matching[0]] if len(matching) == 1 else None
    selected = np.zeros(frame.shape, dtype=bool)
    for pixels in (first_pixels, second_pixels):
        for point in pixels:
            selected[point["y"], point["x"]] = True
    light, measured = luminance_from_frame(frame)
    report = {
        "title": "Animated relief replica run verification",
        "annotation": [[min(rig["centres"]) - 8, min(rows) - 10], [max(rig["centres"]) + 8, min(rows) - 10],
                       [max(rig["centres"]) + 8, max(rows) + 10], [min(rig["centres"]) - 8, max(rows) + 10]],
        "rig": {
            "column_centres_x": rig["centres"],
            "plate_mass": [int(v) for v in rig["mass"]],
            "centring_stiffness": [int(v) for v in rig["centring"]],
            "coupling_stiffness": [int(v) for v in rig["coupling"]],
            "start_bounds_mm": [list(pair) for pair in rig["bounds"]],
        },
        "needle_rows": [
            {"row": rows[0], "time_s": times[0], "reading_mm": [rounded(float(v), 4) for v in first_mm],
             "witness": first_pixels},
            {"row": rows[1], "time_s": times[1], "reading_mm": [rounded(float(v), 4) for v in second_mm],
             "witness": second_pixels},
        ],
        "modal_table": table,
        "candidate_counts": {
            "first_row_only": len(first_only),
            "second_row_only": len(second_only),
            "both_rows_joint": len(matching),
        },
        "matching_start_positions_mm": [[int(v) for v in candidate] for candidate in matching[:24]],
        "reconstructed_start_mm": reconstructed,
        "start_order_check": order_check,
        "verdict": verdict,
        "reason": reason,
        "legend": "Reconstructs every compliant integer release against two quantised needle rows of the same real rig.",
    }
    arrays = {"main": np.where(measured, light, np.nan), "support": measured, "selection": selected}
    return report, arrays
