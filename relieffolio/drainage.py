"""Drainage order planning and independent receipt checking for a relief mould.

The bench has two liquid sources (``A`` and ``B``), four fixed outlets and one
shared mixing chamber.  Every channel follows the fixed direction printed on
the work card; both sources open on the same trip, so a source can never be
drained before the other one is opened.  Quantities are whole ticks.

Liquid that passes through the shared chamber is mixed before it leaves: once
both sources have entered the chamber in the same trip, neither outgoing cup
can be treated as an independent whole-route sample, even when the chamber
splits the mixture back into two cups.

The module reads only what the original photographs actually show: a tick band
whose detector support has a missing site stays unreadable instead of being
replaced by an assumption.
"""

from dataclasses import dataclass, field

from .values import InputError, integer, value_range

SOURCES = ("A", "B")
OUTLETS = ("O1", "O2", "O3", "O4")
# Fixed channel directions as drawn on the work card.
DIRECT_A = ("O1",)
DIRECT_B = ("O2", "O4")
CHAMBER_OUTLETS = ("O3",)
GREEN_GAP = 45
BLUE_GAP = 45
AMBER_GAP = 40
MAX_RUNS = 10

# Procedural work-card geometry (one band per printed line).
CARD_GEOMETRY = {
    "source": {
        "A": {"y": 52, "x0": 130, "stride": 18, "colour": "green", "limit": 8},
        "B": {"y": 84, "x0": 130, "stride": 18, "colour": "blue", "limit": 8},
    },
    "chamber": {"y": 116, "x0": 130, "stride": 18, "colour": "amber", "limit": 6},
    "channels": [
        {"outlet": "O1", "y": 150, "x0": 130, "stride": 18, "limit": 4},
        {"outlet": "O2", "y": 182, "x0": 130, "stride": 18, "limit": 4},
        {"outlet": "O3", "y": 214, "x0": 130, "stride": 18, "limit": 6},
        {"outlet": "O4", "y": 246, "x0": 130, "stride": 18, "limit": 4},
    ],
}
CARD_SIZE = (300, 466)  # height, width

# Procedural independent receipt geometry: up to eight movement rows, each with
# an outlet code chip band, an A tick band, a B tick band and a cup-number band.
RECEIPT_GEOMETRY = {
    "row_y0": [28 + index * 32 for index in range(8)],
    "outlet_x": (26, 42, 58),
    "cup_x": (300, 316, 332, 348),
    "ticks": {
        "A": {"x0": 104, "stride": 16, "limit": 8, "colour": "green"},
        "B": {"x0": 104, "stride": 16, "limit": 8, "colour": "blue"},
    },
    "row_dy": {"outlet": 0, "cup": 0, "A": 10, "B": 20},
}
RECEIPT_SIZE = (300, 466)
RECEIPT_ROW_LIMIT = 8


# --------------------------------------------------------------------------- #
# Colour / tick reading
# --------------------------------------------------------------------------- #

def _classify(rgb):
    r, g, b = (int(v) for v in rgb)
    if g - max(r, b) >= GREEN_GAP:
        return "green"
    if b - max(r, g) >= BLUE_GAP:
        return "blue"
    if r - max(g, b) >= AMBER_GAP:
        return "amber"
    return "grey"


def _read_band(frame, y, x0, stride, limit, expected):
    """Count lit ticks; a missing detector site makes the whole band unreadable."""
    sites = []
    for index in range(limit):
        x = x0 + index * stride
        observed = bool(frame.valid[y, x])
        rgb = frame.rgb[y, x].astype(int).tolist() if observed else None
        lit = _classify(rgb) == expected if observed else None
        sites.append({"x": x, "y": y, "original": observed, "rgb": rgb, "lit": lit})
    if not all(site["original"] for site in sites):
        return None, sites
    return sum(site["lit"] is True for site in sites), sites


def _read_bit(frame, x, y):
    if not bool(frame.valid[y, x]):
        return None
    r, g, b = (int(v) for v in frame.rgb[y, x])
    return 1 if r - max(g, b) >= AMBER_GAP else 0


def _read_chip_number(frame, xs, y):
    bits = [_read_bit(frame, x, y) for x in xs]
    if any(bit is None for bit in bits):
        return None, bits
    value = 0
    for bit in bits:
        value = (value << 1) | bit
    return value, bits


# --------------------------------------------------------------------------- #
# Work card
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class WorkCard:
    source_ticks: dict
    chamber_capacity: int
    channels: tuple
    observed: dict
    fallback_used: tuple = ()

    def __post_init__(self):
        _validate_card(self)
        # Cache the (outlet, source) capacity lookups used by the tight DP loop.
        object.__setattr__(self, "_caps", {
            (channel["outlet"], source): channel["capacity_" + source.lower()]
            for channel in self.channels for source in SOURCES
        })

    def channel(self, outlet):
        for channel in self.channels:
            if channel["outlet"] == outlet:
                return channel
        raise InputError(f"Unknown fixed outlet {outlet}.")


def _fallback_int(raw, label, low, high):
    if raw in (None, ""):
        return None
    return integer(raw, label, low, high)


def parse_work_card(frame, fallback=None):
    """Read the printed directions from the original card photograph.

    ``fallback`` carries separately supplied material-window readings.  They
    are only used for bands the photograph itself cannot read, and every
    substituted field is reported in ``fallback_used`` so the evidence stays
    honest.
    """
    fallback = fallback or {}
    observed = {}
    source_ticks = {}
    fallback_used = []
    for name, geometry in CARD_GEOMETRY["source"].items():
        value, sites = _read_band(frame, geometry["y"], geometry["x0"], geometry["stride"],
                                  geometry["limit"], geometry["colour"])
        observed[f"source_{name}"] = sites
        if value is None:
            value = _fallback_int(fallback.get(f"source_{name}"), f"Source {name} ticks", 0, 24)
            if value is not None:
                fallback_used.append(f"source_{name}")
        source_ticks[name] = value

    chamber_geometry = CARD_GEOMETRY["chamber"]
    chamber, chamber_sites = _read_band(frame, chamber_geometry["y"], chamber_geometry["x0"],
                                        chamber_geometry["stride"], chamber_geometry["limit"],
                                        chamber_geometry["colour"])
    observed["chamber"] = chamber_sites
    if chamber is None:
        chamber = _fallback_int(fallback.get("chamber_capacity"), "Shared chamber capacity", 0, 24)
        if chamber is not None:
            fallback_used.append("chamber_capacity")

    channels = []
    for geometry in CARD_GEOMETRY["channels"]:
        green, green_sites = _read_band(frame, geometry["y"], geometry["x0"], geometry["stride"],
                                        geometry["limit"], "green")
        blue, blue_sites = _read_band(frame, geometry["y"] + 14, geometry["x0"], geometry["stride"],
                                      geometry["limit"], "blue")
        observed[f"channel_{geometry['outlet']}_A"] = green_sites
        observed[f"channel_{geometry['outlet']}_B"] = blue_sites
        if green is None:
            green = _fallback_int(fallback.get(f"{geometry['outlet']}_A"),
                                  f"Channel {geometry['outlet']} source A capacity", 0, 12)
            if green is not None:
                fallback_used.append(f"{geometry['outlet']}_A")
        if blue is None:
            blue = _fallback_int(fallback.get(f"{geometry['outlet']}_B"),
                                 f"Channel {geometry['outlet']} source B capacity", 0, 12)
            if blue is not None:
                fallback_used.append(f"{geometry['outlet']}_B")
        channels.append({"outlet": geometry["outlet"], "capacity_a": green, "capacity_b": blue})

    missing = [
        "source_A" if source_ticks["A"] is None else None,
        "source_B" if source_ticks["B"] is None else None,
        "chamber_capacity" if chamber is None else None,
    ]
    missing += [
        f"{item['outlet']}_{side}"
        for item in channels for side in ("A", "B")
        if item[f"capacity_{side.lower()}"] is None
    ]
    missing = [name for name in missing if name]
    if missing:
        raise InputError("The work card photograph cannot read " + ", ".join(missing)
                         + " and no material-window reading was supplied.")
    card = WorkCard(source_ticks=source_ticks, chamber_capacity=chamber,
                    channels=tuple(channels), observed=observed, fallback_used=tuple(fallback_used))
    return card


def _validate_card(card):
    for name in SOURCES:
        integer(card.source_ticks[name], f"Source {name} ticks", 0, 24)
    integer(card.chamber_capacity, "Shared chamber capacity", 0, 24)
    seen = set()
    for channel in card.channels:
        outlet = channel["outlet"]
        if outlet not in OUTLETS:
            raise InputError("The work card must name the four fixed outlets O1-O4.")
        if outlet in seen:
            raise InputError(f"Outlet {outlet} is drawn more than once on the card.")
        seen.add(outlet)
        for side in ("a", "b"):
            integer(channel[f"capacity_{side}"], f"Channel {outlet} capacity", 0, 12)
    if seen != set(OUTLETS):
        raise InputError("The work card must describe all four fixed outlets.")
    # Each source needs at least one route that can carry liquid; a chamber-only
    # route is valid (it just cannot yield an independent whole-route sample).
    if not any(_cap(card, outlet, "A") for outlet in DIRECT_A + CHAMBER_OUTLETS):
        raise InputError("Source A has no open channel on the card.")
    if not any(_cap(card, outlet, "B") for outlet in DIRECT_B):
        raise InputError("Source B has no open channel on the card.")


# --------------------------------------------------------------------------- #
# Drainage planning
# --------------------------------------------------------------------------- #

def _cap(card, outlet, source):
    return card.channel(outlet)["capacity_" + source.lower()]


def _trip_options(card, a, b):
    """Feasible whole-tick trip allocations as lightweight numeric tuples.

    Each option is ``(a_o1, b_o2, b_o4, a_ch, b_ch)`` — ticks per fixed channel.
    Chamber entries already respect the shared capacity, so callers never
    re-check it.
    """
    caps = card._caps
    o1_max = min(a, caps[("O1", "A")])
    o2_max = min(b, caps[("O2", "B")])
    for a_o1 in range(o1_max + 1):
        for b_o2 in range(o2_max + 1):
            for b_o4 in range(min(b - b_o2, caps[("O4", "B")]) + 1):
                b_left = b - b_o2 - b_o4
                for a_ch in range(min(a - a_o1, caps[("O3", "A")]) + 1):
                    for b_ch in range(min(b_left, caps[("O3", "B")],
                                          card.chamber_capacity - a_ch) + 1):
                        yield (a_o1, b_o2, b_o4, a_ch, b_ch)


def _moves_from_option(option):
    """Expand a numeric trip option back into labelled channel movements."""
    a_o1, b_o2, b_o4, a_ch, b_ch = option
    moves = []
    if a_o1:
        moves.append({"outlet": "O1", "source": "A", "ticks": a_o1, "chamber": False})
    if b_o2:
        moves.append({"outlet": "O2", "source": "B", "ticks": b_o2, "chamber": False})
    if b_o4:
        moves.append({"outlet": "O4", "source": "B", "ticks": b_o4, "chamber": False})
    if a_ch:
        moves.append({"outlet": "O3", "source": "A", "ticks": a_ch, "chamber": True})
    if b_ch:
        moves.append({"outlet": "O3", "source": "B", "ticks": b_ch, "chamber": True})
    return moves


def _stuck(card, remaining):
    """No further whole tick can move along any fixed channel."""
    for source in SOURCES:
        if remaining[source] <= 0:
            continue
        allowed = DIRECT_A if source == "A" else DIRECT_B + CHAMBER_OUTLETS
        if any(_cap(card, outlet, source) > 0 for outlet in allowed):
            return False
    return True


def plan_drainage(card):
    """Find the executable delivery outcomes and rank them by the bench rules.

    The DP state is ``(remaining A, remaining B, A chamber ticks, B chamber
    ticks)``.  Every ranking component is additive over this state, so the best
    suffix combines into the best whole order.  The same pass records the fewest
    trips that reach each state for the alternative summaries.  Ranking (most
    important first): more independent whole-route samples retained, more ticks
    drained, a fully dry mould, fewer chamber ticks, fewer trips.
    """
    initial_a = card.source_ticks["A"]
    initial_b = card.source_ticks["B"]
    start = (initial_a, initial_b, 0, 0)
    memo = {}
    shortest = {start: 0}

    def best(state):
        if state in memo:
            return memo[state]
        a, b, ca, cb = state
        if (a == 0 and b == 0) or _stuck(card, {"A": a, "B": b}):
            memo[state] = (_terminal_value({"A": a, "B": b}, ca, cb), ())
            return memo[state]
        chosen_value = None
        chosen_option = None
        chosen_suffix = ()
        depth = shortest.get(state, 0) + 1
        for option in _trip_options(card, a, b):
            a_o1, b_o2, b_o4, a_ch, b_ch = option
            moved = a_o1 + b_o2 + b_o4 + a_ch + b_ch
            if not moved:
                continue  # an empty trip never helps
            nxt = (a - a_o1 - a_ch, b - b_o2 - b_o4 - b_ch, ca + a_ch, cb + b_ch)
            if nxt not in shortest or depth < shortest[nxt]:
                shortest[nxt] = depth
            suffix_value, suffix_runs = best(nxt)
            value = (
                suffix_value[0],
                suffix_value[1] + moved,
                suffix_value[2],
                suffix_value[3] - (a_ch + b_ch),
                suffix_value[4] - 1,
            )
            if chosen_value is None or value > chosen_value:
                chosen_value, chosen_option, chosen_suffix = value, option, suffix_runs
        if chosen_value is None:
            memo[state] = (_terminal_value({"A": a, "B": b}, ca, cb), ())
        else:
            memo[state] = (chosen_value, (chosen_option,) + chosen_suffix)
        return memo[state]

    _, option_runs = best(start)
    runs = [_moves_from_option(option) for option in option_runs]
    if len(runs) > MAX_RUNS:
        raise InputError("The drainage needs more trips than this bench allows.")
    initial = {"A": initial_a, "B": initial_b}
    chosen = _score(card, initial, runs)

    # Alternative delivery outcomes: one summary per reachable state using the
    # fewest trips that reach it.  Only the chosen plan carries channel rows.
    alternatives = {}
    for (a, b, ca, cb), trips in shortest.items():
        if (a, b, ca, cb) == start:
            continue
        remaining = {"A": a, "B": b}
        drained = {"A": initial_a - a, "B": initial_b - b}
        chamber_sources = {s for s, ticks in (("A", ca), ("B", cb)) if ticks > 0}
        retained = [s for s in SOURCES if remaining[s] == 0 and s not in chamber_sources and drained[s] > 0]
        outcome = (a, b, ca, cb)
        summary = {
            "trips": trips,
            "remaining": remaining,
            "drained": drained,
            "chamber_ticks": ca + cb,
            "dry": a == 0 and b == 0,
            "retained_samples": retained,
            "mixed_sources": sorted(chamber_sources),
            "score": (
                len(retained), drained["A"] + drained["B"],
                1 if a == 0 and b == 0 else 0, -(ca + cb), -trips, -a, -b,
            ),
        }
        if outcome not in alternatives or summary["score"] > alternatives[outcome]["score"]:
            alternatives[outcome] = summary

    chosen_summary = {key: chosen[key] for key in (
        "trips", "remaining", "drained", "chamber_ticks", "dry",
        "retained_samples", "mixed_sources", "channels", "cup_count", "score")}
    distinct = [
        item for item in alternatives.values()
        if (item["remaining"], item["chamber_ticks"], item["mixed_sources"])
        != (chosen_summary["remaining"], chosen_summary["chamber_ticks"], chosen_summary["mixed_sources"])
    ]
    distinct.sort(key=lambda item: item["score"], reverse=True)
    ranked = [chosen_summary] + distinct
    for index, item in enumerate(ranked):
        item["plan_id"] = index
    return ranked


def _terminal_value(remaining, chamber_a, chamber_b):
    """Score components fixed once no further tick can move from a state."""
    retained = sum(
        1 for source in SOURCES
        if remaining[source] == 0 and (chamber_a if source == "A" else chamber_b) == 0
    )
    dry = 1 if all(remaining[source] == 0 for source in SOURCES) else 0
    return retained, 0, dry, -(chamber_a + chamber_b), 0

def _plan_channels(runs):
    rows = []
    cup_seq = 0
    for trip_index, moves in enumerate(runs, start=1):
        # A physical cup per source per outlet on the trip.
        cups = {}
        for move in moves:
            key = (move["outlet"], move["source"])
            if key not in cups:
                cup_seq += 1
                cups[key] = cup_seq
            rows.append({
                "trip": trip_index, "outlet": move["outlet"], "source": move["source"],
                "ticks": move["ticks"], "chamber": move["chamber"], "cup": cups[key],
            })
    return rows, cup_seq


def _score(card, initial, runs):
    channels, cup_count = _plan_channels(runs)
    remaining = dict(initial)
    chamber_ticks = 0
    chamber_sources = set()
    for row in channels:
        remaining[row["source"]] -= row["ticks"]
        if row["chamber"]:
            chamber_ticks += row["ticks"]
            chamber_sources.add(row["source"])
    drained = {source: initial[source] - remaining[source] for source in SOURCES}
    # A source is retained as an independent sample only when none of its
    # liquid ever enters the shared chamber and the whole route is taken out.
    retained = tuple(
        source for source in SOURCES
        if remaining[source] == 0 and source not in chamber_sources and drained[source] > 0
    )
    total_drained = sum(drained.values())
    dry = all(remaining[source] == 0 for source in SOURCES)
    return {
        "runs": runs,
        "trips": len(runs),
        "channels": channels,
        "cup_count": cup_count,
        "remaining": remaining,
        "drained": drained,
        "chamber_ticks": chamber_ticks,
        "dry": dry,
        "retained_samples": list(retained),
        "mixed_sources": sorted(chamber_sources),
        "score": (
            len(retained),
            total_drained,
            1 if dry else 0,
            -chamber_ticks,
            -len(runs),
            -remaining["A"],
            -remaining["B"],
        ),
    }


def order_report(card, ranked):
    # The executable order is always the fully reconstructed plan (the only one
    # with per-segment channel rows and cup numbering), regardless of its rank.
    chosen = next(item for item in ranked if "channels" in item)
    return {
        "title": "Drainage and sample-retention order",
        "work_card": {
            "source_ticks": dict(card.source_ticks),
            "chamber_capacity": card.chamber_capacity,
            "channels": [dict(channel) for channel in card.channels],
            "fallback_used": list(card.fallback_used),
        },
        "statistics": {
            "candidate_plans": len(ranked),
            "chosen_plan": chosen["plan_id"],
            "trips": chosen["trips"],
            "total_drained": sum(chosen["drained"].values()),
            "dry_mould": chosen["dry"],
            "independent_samples": len(chosen["retained_samples"]),
            "chamber_ticks": chosen["chamber_ticks"],
        },
        "chosen_plan": chosen["plan_id"],
        "plan": {
            "plan_id": chosen["plan_id"],
            "dry": chosen["dry"],
            "retained_samples": chosen["retained_samples"],
            "mixed_sources": chosen["mixed_sources"],
            "remaining": chosen["remaining"],
            "drained": chosen["drained"],
            "chamber_ticks": chosen["chamber_ticks"],
            "channels": chosen["channels"],
        },
        "alternatives": [
            {
                "plan_id": item["plan_id"], "dry": item["dry"],
                "retained_samples": item["retained_samples"],
                "mixed_sources": item["mixed_sources"],
                "remaining": item["remaining"], "drained": item["drained"],
                "chamber_ticks": item["chamber_ticks"], "trips": item["trips"],
            }
            for item in ranked[1:6]
        ],
        "legend": ("Both sources open on every trip and quantities are whole ticks. "
                   "Chamber liquid is mixed before it leaves, so a chamber route can never "
                   "be an independent whole-route sample."),
    }


# --------------------------------------------------------------------------- #
# Independent receipt (Relief stock repeat style: separate photo, real labels)
# --------------------------------------------------------------------------- #

def parse_receipt(frame):
    """Read the actual filled receipt rows: outlet, A ticks, B ticks, cup.

    Blank rows (no outlet code and cup 0) are simply unused.  Any partially
    unreadable band is reported instead of guessed.
    """
    geometry = RECEIPT_GEOMETRY
    rows = []
    unreadable = []
    for index, y0 in enumerate(geometry["row_y0"]):
        outlet_code, outlet_bits = _read_chip_number(frame, geometry["outlet_x"], y0)
        a_value, a_sites = _read_band(
            frame, y0 + geometry["row_dy"]["A"], geometry["ticks"]["A"]["x0"],
            geometry["ticks"]["A"]["stride"], geometry["ticks"]["A"]["limit"], "green")
        b_value, b_sites = _read_band(
            frame, y0 + geometry["row_dy"]["B"], geometry["ticks"]["B"]["x0"],
            geometry["ticks"]["B"]["stride"], geometry["ticks"]["B"]["limit"], "blue")
        cup, cup_bits = _read_chip_number(frame, geometry["cup_x"], y0)
        blank = outlet_code == 0 and cup == 0 and a_value == 0 and b_value == 0
        row_unreadable = []
        outlet = None
        if outlet_code is None or outlet_code not in range(len(OUTLETS) + 1):
            row_unreadable.append("outlet")
        elif outlet_code:
            outlet = OUTLETS[outlet_code - 1]
        if a_value is None:
            row_unreadable.append("source_A")
        if b_value is None:
            row_unreadable.append("source_B")
        if cup is None or not 0 <= cup <= 15:
            row_unreadable.append("cup")
        if row_unreadable:
            unreadable.append({"row": index + 1, "fields": row_unreadable})
        if blank and not row_unreadable:
            continue
        rows.append({
            "row": index + 1, "outlet": outlet,
            "source_a_ticks": a_value, "source_b_ticks": b_value, "cup": cup,
            "outlet_bits": outlet_bits, "cup_bits": cup_bits,
            "a_sites": a_sites, "b_sites": b_sites, "unreadable": row_unreadable,
        })
    if len(rows) > RECEIPT_ROW_LIMIT:
        raise InputError("The receipt carries more filled rows than this bench allows.")
    return rows, unreadable


def _movements_from_rows(rows):
    movements = []
    for row in rows:
        for source, ticks in (("A", row["source_a_ticks"]), ("B", row["source_b_ticks"])):
            if ticks:
                movements.append({"outlet": row["outlet"], "source": source,
                                  "ticks": ticks, "cup": row["cup"], "row": row["row"]})
    return movements


def check_receipt(card, plan, rows, unreadable):
    """Compare the actual receipt labels against the saved executable order."""
    violations = []
    observed = [row for row in rows if row["outlet"] is not None and row["cup"]]
    movements = _movements_from_rows(observed)

    # Cup hygiene: one number is one physical cup, never emptied mid-run.
    cup_sources = {}
    totals = {"A": 0, "B": 0}
    for movement in movements:
        totals[movement["source"]] += movement["ticks"]
        cup_sources.setdefault(movement["cup"], set()).add(movement["source"])
    contaminated_cups = sorted(cup for cup, sources in cup_sources.items() if len(sources) > 1)

    planned_movements = [
        {"outlet": item["outlet"], "source": item["source"], "ticks": item["ticks"], "cup": item["cup"]}
        for item in plan["channels"]
    ]
    actual_key = sorted((m["outlet"], m["source"], m["ticks"], m["cup"]) for m in movements)
    planned_key = sorted((m["outlet"], m["source"], m["ticks"], m["cup"]) for m in planned_movements)
    if actual_key != planned_key:
        if len(movements) != len(planned_movements):
            violations.append(
                f"The receipt records {len(movements)} filled movements but the order has "
                f"{len(planned_movements)} planned movements."
            )
        for movement in movements:
            match = next((item for item in planned_movements if item["cup"] == movement["cup"]), None)
            if match is None:
                violations.append(f"Cup {movement['cup']} is not one of the cups numbered on the order.")
                continue
            if match["outlet"] != movement["outlet"]:
                violations.append(
                    f"Cup {movement['cup']} caught {movement['outlet']}; the order places it at {match['outlet']}.")
            if match["source"] != movement["source"]:
                violations.append(
                    f"Cup {movement['cup']} caught source {movement['source']}; the order fills it from {match['source']}.")
            if match["ticks"] != movement["ticks"]:
                violations.append(
                    f"Cup {movement['cup']} holds {movement['ticks']} ticks of {movement['source']}; "
                    f"the order fixes {match['ticks']}.")

    # Capacity and fixed-direction rules checked directly from the real labels.
    # Rows sharing a cup are one simultaneous trip; a per-outlet per-source
    # total beyond the channel capacity means the bench was overloaded.
    per_cup = {}
    for movement in movements:
        per_cup.setdefault(movement["cup"], []).append(movement)
    for cup, cup_movements in per_cup.items():
        load = {}
        chamber = 0
        for movement in cup_movements:
            if movement["source"] == "A" and movement["outlet"] not in DIRECT_A + CHAMBER_OUTLETS:
                violations.append(f"Source A has no fixed channel to {movement['outlet']} (cup {cup}).")
            if movement["source"] == "B" and movement["outlet"] not in DIRECT_B:
                violations.append(f"Source B has no fixed channel to {movement['outlet']} (cup {cup}).")
            key = (movement["outlet"], movement["source"])
            load[key] = load.get(key, 0) + movement["ticks"]
            if movement["outlet"] in CHAMBER_OUTLETS:
                chamber += movement["ticks"]
        for (outlet, source), ticks in load.items():
            capacity = _cap(card, outlet, source)
            if ticks > capacity:
                violations.append(
                    f"Cup {cup}: {outlet} received {ticks} ticks of source {source} but its fixed channel "
                    f"only passes {capacity} per trip.")
        if chamber > card.chamber_capacity:
            violations.append(
                f"Cup {cup}: the shared chamber mixed {chamber} ticks on one trip but only holds "
                f"{card.chamber_capacity}.")

    initial = dict(card.source_ticks)
    remaining = {source: initial[source] - totals[source] for source in SOURCES}
    for source in SOURCES:
        if remaining[source] < 0:
            violations.append(
                f"Source {source} receipt totals {totals[source]} ticks, more than the {initial[source]} "
                f"ticks printed on the card.")

    # Independent whole-route samples from actual cup contents.
    chamber_sources = {m["source"] for m in movements if m["outlet"] in CHAMBER_OUTLETS}
    retained = []
    for source in SOURCES:
        if remaining[source] == 0 and source not in chamber_sources and totals[source] > 0:
            source_cups = {cup for cup, sources in cup_sources.items() if source in sources}
            if source_cups and not (source_cups & set(contaminated_cups)):
                retained.append(source)
    dry = all(remaining[source] == 0 for source in SOURCES)

    if unreadable:
        status = "pending"
    elif violations:
        status = "rejected"
    else:
        status = "confirmed"

    delivery = {
        "dry_mould": dry,
        "independent_samples": retained,
        "mixed_sources": sorted(chamber_sources),
        "contaminated_cups": contaminated_cups,
        "remaining": remaining,
        "totals": totals,
    }
    if status == "confirmed":
        if dry and retained:
            headline = ("Confirmed: the mould is dry and whole-route sample(s) "
                        + ", ".join(retained) + " are retained.")
        elif retained:
            left = [f"source {source} {remaining[source]} tick(s) unpassed"
                    for source in SOURCES if remaining[source]]
            headline = ("Confirmed: independent whole-route sample(s) " + ", ".join(retained)
                        + " are retained; not a dry handover (" + "; ".join(left) + ").")
        elif dry:
            headline = ("Confirmed as a dry handover; no independent sample survives because "
                        "chamber mixing involved " + ", ".join(sorted(chamber_sources)) + ".")
        else:
            headline = "Confirmed within order limits but neither a dry handover nor a whole-route sample."
    elif status == "rejected":
        headline = "Rejected by the actual receipt labels: " + " ".join(violations)
    else:
        headline = ("Held pending: the original receipt has unreadable fields, "
                    "so it can neither verify nor exclude yet.")

    return {
        "status": status,
        "headline": headline,
        "delivery": delivery,
        "violations": violations,
        "unreadable": unreadable,
        "rows": [
            {key: value for key, value in row.items() if not key.endswith("_sites")}
            for row in rows
        ],
        "legend": ("A cup that receives both sources at any point is a mixture and cannot be counted "
                   "as either route's independent sample. Missing original readings stay pending."),
    }
