#!/usr/bin/env python3 -I
"""Reopen every saved finding through the reproduce endpoint and run the
negative-case gates required by the work card."""
import json
import sys
import urllib.error
import urllib.request

sys.path.insert(0, "/opt/pointwise-env/site-packages")

BASE = "http://127.0.0.1:8283"
LEGS = {"A": (152, 72), "B": (180, 72), "C": (152, 100), "D": (180, 100)}
PRESSES = {"left": (159, 79), "right": (173, 93)}
ORIGINAL_RGB = (48, 46, 44)
RED_RGB = (216, 35, 42)
PRESS_LOAD = 12


def post(url, payload):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def get(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def grey_to_ke(rgb):
    if rgb[0] != rgb[1] or rgb[1] != rgb[2]:
        return None
    value = (rgb[0] - 40) / 10.0
    return int(round(value)) if abs(value - round(value)) < 1e-9 else None


def evaluate(press_rgb_table, original_rgb_table, label):
    """Same gate logic as verify_order.py, fed by an arbitrary photo table."""
    # Original order.
    for leg, (x, y) in LEGS.items():
        if tuple(original_rgb_table[f"{x},{y}"]) != ORIGINAL_RGB:
            return "REJECT", f"{label}: original spot {leg} colour mismatch"
    # Red press cell.
    reds = [name for name, (x, y) in PRESSES.items()
            if tuple(press_rgb_table[f"{x},{y}"]) == RED_RGB]
    if len(reds) == 0:
        return "PENDING", f"{label}: no red press cell evidence"
    if len(reds) > 1:
        return "REJECT", f"{label}: multiple red press cells"
    active = reds[0]
    # Receipts.
    measured, installed = {}, {}
    for leg, (x, y) in LEGS.items():
        rgb = tuple(press_rgb_table[f"{x},{y}"])
        if rgb == ORIGINAL_RGB:
            continue
        ke = grey_to_ke(rgb)
        if ke is None or not (1 <= ke <= 10):
            return "REJECT", f"{label}: leg {leg} receipt invalid ({rgb})"
        measured[leg], installed[leg] = ke, (x, y)
    if len(installed) != 3:
        return "REJECT", f"{label}: expected three installed legs, found {len(installed)}"
    px, py = PRESSES[active]
    total = sum(measured.values())
    mx = sum(ke * installed[leg][0] for leg, ke in measured.items()) - PRESS_LOAD * px
    my = sum(ke * installed[leg][1] for leg, ke in measured.items()) - PRESS_LOAD * py
    if total != PRESS_LOAD or abs(mx) > 1e-9 or abs(my) > 1e-9:
        return "REJECT", (f"{label}: equilibrium fails total={total} Mx={mx} My={my}; "
                          "a legal total alone cannot release it")
    return "ACCEPT", f"{label}: {active} press signed off"


def main():
    state = json.load(open("/workspace/analysis/api_state.json", encoding="utf-8"))

    print("== reproduce (reopen and recalculate) ==")
    for key in ("ledger_finding", "repeat_finding", "installed_finding"):
        status, body = post(f"{BASE}/api/results/{state[key]}/reproduce", {})
        assert status == 200, body
        print(f"  {key}: match={body['match']} report_match={body['report_match']} "
              f"planes={len(body['compared_planes'])}")
        assert body["match"] is True

    print("\n== reopen finding detail ==")
    detail = get(f"{BASE}/api/results/{state['installed_finding']}")
    print("  review decision:", detail["review"]["decision"]["status"],
          "| eligible:", detail["review"]["eligibility"]["eligible"])
    print("  source capture:", detail["captures"][0] == state["press_capture"])

    # Build the real photo table through the API readings.
    def table(capture):
        out = {}
        for x, y in list(LEGS.values()) + list(PRESSES.values()):
            observation = get(f"{BASE}/api/captures/{capture}/read?x={x}&y={y}&radius=0")
            out[f"{x},{y}"] = observation["centre_rgb"]
        return out

    real_press = table(state["press_capture"])
    real_original = table(state["original_capture"])

    print("\n== gate: real evidence ==")
    print(" ", *evaluate(real_press, real_original, "real photo"))

    print("\n== negative case 1: swapped plate forces (moments mismatch) ==")
    swapped = dict(real_press)
    swapped["152,72"] = [70, 70, 70]   # A forged down to 3 ke
    swapped["180,72"] = [100, 100, 100]  # B forged up to 6 ke; total stays 12
    print(" ", *evaluate(swapped, real_original, "swap A/B"))

    print("\n== negative case 2: every leg in 1..10 and total 12, moments wrong ==")
    bad_moment = dict(real_press)
    bad_moment["152,72"] = [50, 50, 50]    # A = 1 ke
    bad_moment["180,72"] = [110, 110, 110]  # B = 7 ke
    bad_moment["152,100"] = [80, 80, 80]    # C = 4 ke -> total 12, all in range
    print(" ", *evaluate(bad_moment, real_original, "moment-only failure"))

    print("\n== negative case 3: required pressed cell missing ==")
    no_red = dict(real_press)
    no_red["159,79"] = [207, 203, 193]
    print(" ", *evaluate(no_red, real_original, "no red cell"))

    print("\n== negative case 4: non-neutral (forged colour) receipt ==")
    forged = dict(real_press)
    forged["152,72"] = [100, 90, 100]
    print(" ", *evaluate(forged, real_original, "forged receipt"))


if __name__ == "__main__":
    main()
