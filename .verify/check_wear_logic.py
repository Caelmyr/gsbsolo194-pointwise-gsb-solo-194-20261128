"""Behaviour checks for the relief ledger head choice and wear receipt judgement."""
import sys

sys.path.insert(0, "/workspace")

from relieffolio.profile_receipt import (
    DEPTH_MAX,
    feasible_shapes,
    narrow_compatibility,
    wear_judgement,
    wide_compatibility,
)

WIDE = ("first_pair", "middle_pair", "last_pair")
NARROW = ("inner_left", "inner_right")
ALL = (*WIDE, *NARROW)
PASS, FAIL = 0, 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


def wide_values(first=None, middle=None, last=None):
    return {"first_pair": first, "middle_pair": middle, "last_pair": last,
            "inner_left": None, "inner_right": None}


def narrow_values(left=None, right=None):
    return {"first_pair": None, "middle_pair": None, "last_pair": None,
            "inner_left": left, "inner_right": right}


print("== feasible shape enumeration ==")
# A+B=2, B+C=4, C+D=4 has several decompositions, all within 0..3.
shapes = feasible_shapes([((0, 1), 2), ((1, 2), 4), ((2, 3), 4)])
check("demo register has multiple legal shapes", len(shapes) > 1, shapes)
check("every shape point is a whole 0..3 mark",
      all(DEPTH_MAX >= v >= 0 for row in shapes for v in row))
check("each shape actually satisfies the observed pair sums",
      all((a + b == 2 and b + c == 4 and c + d == 4) for a, b, c, d in shapes))
# Impossible sum: max pair sum is 6.
check("sum 7 admits no legal shape", feasible_shapes([((0, 1), 7)]) == [])
check("missing gauges leave every shape free", len(feasible_shapes([])) == 4 ** 4)

print("== wide head: non-increasing pair rule ==")
before = wide_values(2, 4, 4)
after = wide_values(1, 3, 3)
result = wide_compatibility(before, after)
check("compatible demo wear", result["status"] == "compatible", result["reason"])
check("whole band wear from end sums is 2", result["whole_band_wear_ticks"] == 2, result)
check("possible shapes are reported as counts only",
      isinstance(result["possible_before_shapes"], int) and "shape_rows" not in result)

# All three sums increased -> every feasible pair must increase somewhere.
bigger = wide_values(3, 5, 5)
result_up = wide_compatibility(before, bigger)
check("uniformly larger gauges are incompatible", result_up["status"] == "incompatible", result_up["reason"])

# Contradictory readings admit no shape at all.
bad = wide_values(7, 0, 0)
check("illegal gauge evidence is incompatible",
      wide_compatibility(bad, after)["status"] == "incompatible")

print("== wide head: missing original readings ==")
# Middle pair unmeasured on both sides; end pairs still support the band total.
gap_before = wide_values(2, None, 4)
gap_after = wide_values(1, None, 3)
gapped = wide_compatibility(gap_before, gap_after)
check("end-only readings can still confirm compatibility", gapped["status"] == "compatible", gapped["reason"])
check("end pair total retained with middle missing", gapped["whole_band_wear_ticks"] == 2)
check("full total stays missing with the middle pair unread",
      gapped["before_total_ticks"] is None and gapped["after_total_ticks"] is None)
check("read end sums are still reported",
      gapped["before_end_pair_ticks"] == 6 and gapped["after_end_pair_ticks"] == 4)
check("missing gauge is listed", gapped["missing_origin_gauges"] == ["middle_pair"])
check("decomposition values never become point measurements",
      all(row["measured_origin"] == row["observed"] for row in gapped["before_gauges"]))

# Nothing observed at all -> pending, never a pass.
blank = wide_compatibility(wide_values(), wide_values())
check("no readings stays pending", blank["status"] == "pending", blank["reason"])

print("== narrow head: two inner origins only ==")
n_before = narrow_values(1, 3)
n_after = narrow_values(0, 0)
narrow = narrow_compatibility(n_before, n_after)
check("narrow non-increasing is compatible", narrow["status"] == "compatible", narrow["reason"])
wear = {row["origin"]: row["wear_ticks"] for row in narrow["inner_gauges"]}
check("per-origin wear B=1, C=3", wear == {"B": 1, "C": 3}, wear)
check("narrow never claims a whole-band total", narrow["whole_band_wear_ticks"] is None)
check("narrow increase is incompatible",
      narrow_compatibility(n_before, narrow_values(2, 3))["status"] == "incompatible")
check("one complete measured pair can still confirm compatibility",
      narrow_compatibility(narrow_values(1, None), narrow_values(0, None))["status"] == "compatible")
check("narrow evidence without a complete pair stays pending",
      narrow_compatibility(narrow_values(1, 3), narrow_values(None, None))["status"] == "pending")

print("== head agreement on the receipt ==")
agree = wear_judgement("wide", "wide", before, after)
check("matching heads reach the comparison", agree["status"] == "compatible")
clash = wear_judgement("wide", "narrow", before, n_after)
check("wrong attachment head is incompatible", clash["status"] == "incompatible", clash["reason"])
check("clash does not run the depth comparison", clash["comparison"] is None)
unclear = wear_judgement("wide", None, before, after)
check("ambiguous attachment mark stays pending", unclear["status"] == "pending")
no_ledger = wear_judgement(None, "wide", {key: None for key in ALL}, after)
check("no saved register stays pending", no_ledger["status"] == "pending")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
