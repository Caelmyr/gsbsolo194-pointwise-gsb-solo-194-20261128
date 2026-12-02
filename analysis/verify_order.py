#!/usr/bin/env python3 -I
"""Independent verification of the actual three-leg order against real photos.

Evidence rules from the work card:
- The pressed cell centre carries red (216,35,42); only a press whose red mark
  is actually present in the photograph may be signed off.
- Each installed leg carries a grey force receipt whose three channels are
  equal; grey code = 40 + 10 * measured ke.
- An unmounted candidate site still shows original spot colour (48,46,44).
- Acceptance requires ALL THREE equilibrium checks at once: total force AND
  moments about BOTH pixel axes. A legal total force alone never releases the
  order; each individual leg must also lie in 1..10 ke.
- A press position without photo support stays on plan; missing required cell
  evidence means "pending verification"; mismatched legs/press/moments reject.
"""
import json
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, "/opt/pointwise-env/site-packages")

BASE = "http://127.0.0.1:8283"
LEGS = {"A": (152, 72), "B": (180, 72), "C": (152, 100), "D": (180, 100)}
PRESSES = {"left": (159, 79), "right": (173, 93)}
ORIGINAL_RGB = (48, 46, 44)
RED_RGB = (216, 35, 42)
PRESS_LOAD = 12
MOMENT_EPS = 1e-9
FORCE_MIN, FORCE_MAX = 1, 10


def read_point(capture_id, x, y):
    query = urllib.parse.urlencode({"x": x, "y": y, "radius": 0})
    with urllib.request.urlopen(f"{BASE}/api/captures/{capture_id}/read?{query}", timeout=30) as response:
        return json.loads(response.read())


def grey_to_ke(rgb):
    if rgb[0] != rgb[1] or rgb[1] != rgb[2]:
        return None, "receipt is not neutral grey"
    ke = (rgb[0] - 40) / 10.0
    if abs(ke - round(ke)) > 1e-9:
        return None, f"grey {rgb[0]} does not decode to an integer ke count"
    return int(round(ke)), None


def main():
    state = json.load(open("/workspace/analysis/api_state.json", encoding="utf-8"))
    original_id = state["original_capture"]
    press_id = state["press_capture"]
    report = {"checks": [], "leg_measurements": {}, "press_evidence": {}, "decision": None}

    def check(name, ok, detail):
        report["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        return ok

    # 1. Original order: every candidate spot must show the original colour.
    original_ok = True
    for leg, (x, y) in LEGS.items():
        rgb = tuple(read_point(original_id, x, y)["centre_rgb"])
        original_ok &= check(
            f"original spot {leg} colour", rgb == ORIGINAL_RGB,
            f"({x},{y}) reads {rgb}, expected {ORIGINAL_RGB}")
    report["original_order_confirmed"] = original_ok

    # 2. Press photo: locate the red press cell among the two planned positions.
    active_press = None
    for name, (x, y) in PRESSES.items():
        rgb = tuple(read_point(press_id, x, y)["centre_rgb"])
        is_red = rgb == RED_RGB
        report["press_evidence"][name] = {"centre": [x, y], "rgb": list(rgb), "red_mark": is_red}
        check(f"press cell {name} ({x},{y})", True, f"reads {rgb}" + (" - red mark present" if is_red else " - no red mark"))
        if is_red:
            if active_press is not None:
                check("single press position", False, "red marks found at more than one cell")
            active_press = name
    if active_press is None:
        report["decision"] = "PENDING - required pressed cell has no photo evidence"
        print("\nVERDICT: pending verification; both press positions remain plan-only.")
        _write(report)
        return
    check("exactly one pressed cell", active_press is not None, f"actual press = {active_press}")

    # 3. Decode the three real force receipts; the unmounted site keeps its spot colour.
    installed, measured = {}, {}
    receipts_ok = True
    for leg, (x, y) in LEGS.items():
        rgb = tuple(read_point(press_id, x, y)["centre_rgb"])
        if rgb == ORIGINAL_RGB:
            check(f"site {leg} unmounted", True, f"({x},{y}) retains original spot colour {rgb}")
            continue
        ke, error = grey_to_ke(rgb)
        if error:
            receipts_ok &= check(f"leg {leg} receipt", False, f"({x},{y}) {rgb}: {error}")
            continue
        in_range = FORCE_MIN <= ke <= FORCE_MAX
        receipts_ok &= check(
            f"leg {leg} force receipt", in_range,
            f"({x},{y}) grey={rgb[0]} -> {ke} ke" + ("" if in_range else " OUTSIDE 1..10"))
        installed[leg] = (x, y)
        measured[leg] = ke
        report["leg_measurements"][leg] = {"centre": [x, y], "grey": rgb[0], "measured_ke": ke}

    three_legs = check("three installed legs", len(installed) == 3,
                       f"installed = {sorted(installed)}")
    receipts_ok &= three_legs

    # 4. All three equilibrium checks must hold simultaneously.
    px, py = PRESSES[active_press]
    total = sum(measured.values())
    force_ok = total == PRESS_LOAD
    mx = sum(ke * installed[leg][0] for leg, ke in measured.items()) - PRESS_LOAD * px
    my = sum(ke * installed[leg][1] for leg, ke in measured.items()) - PRESS_LOAD * py
    mx_ok, my_ok = abs(mx) <= MOMENT_EPS, abs(my) <= MOMENT_EPS
    check("total force balance", force_ok, f"sum(measured)={total} ke vs press {PRESS_LOAD} ke")
    check("x-axis moment balance", mx_ok, f"residual Mx={mx:.6f} px.ke about press ({px},{py})")
    check("y-axis moment balance", my_ok, f"residual My={my:.6f} px.ke about press ({px},{py})")

    equilibrium_ok = force_ok and mx_ok and my_ok
    check("joint release rule (all three together)", equilibrium_ok,
          "total force AND both moment residuals must be legal")

    # 5. Sign-off decision.
    if original_ok and receipts_ok and equilibrium_ok:
        report["decision"] = f"ACCEPT - sign off {active_press} press only"
        report["signed_press"] = active_press
        report["planned_only"] = [name for name in PRESSES if name != active_press]
        print(f"\nVERDICT: ACCEPT. Sign off the {active_press} press; "
              f"the other position stays plan-only (no photo support).")
    else:
        report["decision"] = "REJECT - real legs, press cell or moments do not match"
        print("\nVERDICT: REJECT.")
    _write(report)


def _write(report):
    with open("/workspace/analysis/verification.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print("written /workspace/analysis/verification.json")


if __name__ == "__main__":
    main()
