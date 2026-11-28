"""End-to-end checks through the Flask API with a temporary evidence store."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/opt/pointwise-env/site-packages")

from relieffolio.demo import HEIGHT, WIDTH, survey_frames
from relieffolio.frame import Frame, Scene
from relieffolio.web import create_app

PASS, FAIL = 0, 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


with tempfile.TemporaryDirectory() as root:
    os.environ["RELIEFFOLIO_DATA"] = root
    app = create_app(root)
    store = app.evidence_store
    client = app.test_client()

    demo = client.post("/api/workspaces/demo", json={}).get_json()
    ws = demo["id"]

    # A receipt-sized frame with neither attachment indicator active.
    blank_scene = Scene.read({
        "name": "H-14 · Ambiguous head receipt", "captured_at": "2026-11-28T10:00:00+00:00",
        "orientation": "upright", "light_mode": "reflected",
        "instrument": "H-14 calibrated discrete depth card",
        "specimen_kind": "wear-receipt", "specimen_part": "relief-field", "mm_per_pixel": .1,
        "notes": "Synthetic ambiguous attachment witness.",
    }, synthetic=True)
    ambiguous_frame = Frame(np.full((HEIGHT, WIDTH, 3), 90, dtype=np.uint8),
                            np.ones((HEIGHT, WIDTH), dtype=bool), blank_scene)
    with app.app_context():
        ambiguous_id = store.add_capture(ws, ambiguous_frame).id

    overview = client.get(f"/api/workspaces/{ws}").get_json()
    captures = overview["captures"]
    check("demo creates the five relief cards", len(captures) == 6, len(captures))
    by_name = {item["measurement"]["name"]: item["id"] for item in captures}
    register = by_name["H-14 · Original relief register"]
    wide_receipt = by_name["H-14 · Wide wear receipt"]
    wide_check = by_name["H-14 · Wide check receipt"]
    stock = by_name["H-14 · Relief stock reference"]
    narrow_receipt = by_name["H-14 · Narrow wear receipt"]
    check("ambiguous receipt was added", ambiguous_id not in (register, wide_receipt))

    def measure(capture, operation, params=None, save=False, extra=None):
        body = {"operation": operation, "captures": [capture], "params": params or {}, "save": save}
        if extra:
            body.update(extra)
        response = client.post(f"/api/workspaces/{ws}/measure", json=body)
        return response.status_code, response.get_json()

    print("== relief ledger head choice and persistence ==")
    code, wide_ledger = measure(register, "relief-ledger",
                                {"recorded_head": "wide", "points": [[70, 53], [406, 224]]}, True)
    check("wide ledger saves", code == 201, wide_ledger)
    check("saved ledger records the wide head",
          wide_ledger["report"]["guidance"]["recorded_head"] == "wide")
    before = wide_ledger["report"]["guidance"]["before"]
    check("original five gauge readings are kept", set(before) == set(
        ("first_pair", "middle_pair", "last_pair", "inner_left", "inner_right")))
    check("register wide readings are 2/4/4",
          [before[k] for k in ("first_pair", "middle_pair", "last_pair")] == [2, 4, 4], before)

    code, narrow_ledger = measure(register, "relief-ledger",
                                  {"recorded_head": "narrow", "points": [[70, 53], [406, 224]]}, True)
    check("narrow ledger saves separately", code == 201)
    check("saved ledger records the narrow head",
          narrow_ledger["report"]["guidance"]["recorded_head"] == "narrow")

    bad = measure(register, "relief-ledger", {"recorded_head": "triple"})
    check("invalid head rejected", bad[0] == 400)

    print("== wide wear receipt: attachment witness + non-increasing shapes ==")
    guide = wide_ledger["report"]["guidance"]
    code, receipt = measure(wide_receipt, "wear-receipt", {"relief_finding": guide}, True)
    check("wear receipt saves", code == 201, receipt)
    stats = receipt["report"]["statistics"]
    check("receipt sees the wide attachment", stats["receipt_head"] == "wide", stats)
    check("head agreement reported", stats["head_agreement"] is True)
    check("wide receipt is compatible", stats["compatibility"] == "compatible", receipt["report"]["decision"])
    check("whole band wear reported", stats["whole_band_wear_ticks"] == 2, stats)
    check("decision allows verification", receipt["report"]["decision"]["usable"] is True)
    comparison = receipt["report"]["wear_judgement"]["comparison"]
    check("possible shapes counted, never listed as points",
          isinstance(comparison["possible_before_shapes"], int) and "shape_rows" not in comparison)

    print("== verify finding is controlled by the judgement ==")
    rid = receipt["id"]
    detail = client.get(f"/api/results/{rid}").get_json()
    check("compatible finding is eligible", detail["review"]["eligibility"]["eligible"] is True)
    review = client.post(f"/api/results/{rid}/review",
                         json={"status": "verified", "revision": 0, "reviewer": "QC", "note": ""})
    check("compatible finding can be verified", review.status_code == 201, review.get_json())

    print("== incompatible evidence blocks verification ==")
    code, clash = measure(narrow_receipt, "wear-receipt",
                          {"relief_finding": wide_ledger["report"]["guidance"]}, True)
    check("wide guide on a narrow-marked receipt saves", code == 201)
    check("head mismatch is incompatible",
          clash["report"]["decision"]["status"] == "incompatible", clash["report"]["decision"])
    check("incompatible finding is not eligible",
          client.get(f"/api/results/{clash['id']}").get_json()["review"]["eligibility"]["eligible"] is False)
    blocked = client.post(f"/api/results/{clash['id']}/review",
                          json={"status": "verified", "revision": 0, "reviewer": "QC", "note": ""})
    check("verify is refused", blocked.status_code == 400)

    print("== ambiguous attachment witness stays pending ==")
    # A receipt image whose two attachment indicators do not resolve to one head.
    code, unclear = measure(ambiguous_id, "wear-receipt",
                            {"relief_finding": narrow_ledger["report"]["guidance"]}, True)
    check("a receipt without a single active mark stays pending",
          unclear["report"]["decision"]["status"] == "pending", unclear["report"]["decision"])
    check("pending finding is not eligible",
          client.get(f"/api/results/{unclear['id']}").get_json()["review"]["eligibility"]["eligible"] is False)

    print("== check receipt whose readings increase is rejected ==")
    code, check_receipt = measure(wide_check, "wear-receipt", {"relief_finding": guide}, True)
    stats = check_receipt["report"]["statistics"]
    check("check receipt still reads the wide head", stats["receipt_head"] == "wide")
    check("increasing check readings fail the non-increasing rule",
          check_receipt["report"]["decision"]["status"] == "incompatible",
          check_receipt["report"]["decision"])
    check("rejected finding cannot be verified",
          client.get(f"/api/results/{check_receipt['id']}").get_json()
          ["review"]["eligibility"]["eligible"] is False)

    print("== narrow wear receipt: inner wear only, no band total ==")
    code, narrow = measure(narrow_receipt, "wear-receipt",
                           {"relief_finding": narrow_ledger["report"]["guidance"]}, True)
    check("narrow receipt saves", code == 201, narrow)
    stats = narrow["report"]["statistics"]
    check("receipt sees the narrow attachment", stats["receipt_head"] == "narrow", stats)
    check("narrow receipt is compatible", stats["compatibility"] == "compatible")
    check("narrow receipt never gives a whole-band total", stats["whole_band_wear_ticks"] is None)
    inner = narrow["report"]["wear_judgement"]["comparison"]["inner_gauges"]
    wear = {row["origin"]: row["wear_ticks"] for row in inner}
    check("B and C wear come from actual before/after values", wear == {"B": 1, "C": 1}, wear)
    check("narrow comparison carries no wide shape decomposition",
          "before_gauges" not in narrow["report"]["wear_judgement"]["comparison"])

    print("== reload restores the saved head choice ==")
    saved = client.get(f"/api/workspaces/{ws}/results").get_json()["results"]
    heads = sorted(item["report"]["guidance"]["recorded_head"]
                   for item in saved if item["operation"] == "relief-ledger")
    check("both head choices survive reload", heads == ["narrow", "wide"], heads)

    print("== pending evidence stays unverifiable ==")
    code, pending = measure(wide_receipt, "wear-receipt", {}, True)
    check("receipt without a register is pending",
          pending["report"]["decision"]["status"] == "pending", pending["report"]["decision"])
    check("pending finding is not eligible",
          client.get(f"/api/results/{pending['id']}").get_json()["review"]["eligibility"]["eligible"] is False)

    print("== reproduction still matches the saved report ==")
    rerun = client.post(f"/api/results/{rid}/reproduce", json={}).get_json()
    check("saved finding reproduces exactly", rerun["match"] is True, rerun)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
