"""HTTP-level walkthrough of the wide and narrow one-shot wear flows."""
import json
import os
import urllib.request

BASE = "http://127.0.0.1:" + os.environ.get("RELIEFFOLIO_PORT", "8299")


def call(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req) as response:
        return json.load(response)


ws = call("/api/workspaces")["workspaces"][0]["id"]
captures = call(f"/api/workspaces/{ws}")["captures"]
register, wide_card, check_card, _stock, narrow_card = [item["id"] for item in captures]


def measure(capture, operation, params, save=True):
    return call(f"/api/workspaces/{ws}/measure",
                {"operation": operation, "captures": [capture], "params": params, "save": save})


def ledger(head):
    return measure(register, "relief-ledger", {"recorded_head": head})["report"]["guidance"]


def receipt(capture, guide):
    return measure(capture, "wear-receipt", {"relief_finding": guide})["report"]


print("== wide head ==")
wide_guide = ledger("wide")
for label, capture in (("wide wear card", wide_card), ("wide check card", check_card),
                       ("narrow card (wrong head)", narrow_card)):
    report = receipt(capture, wide_guide)
    stats = report["statistics"]
    print(f"{label:24} head={stats['receipt_head']} agreement={stats['head_agreement']} "
          f"status={stats['compatibility']:12} band_wear={stats['whole_band_wear_ticks']}")

print("\n== narrow head ==")
narrow_guide = ledger("narrow")
report = receipt(narrow_card, narrow_guide)
stats = report["statistics"]
comparison = report["wear_judgement"]["comparison"]
print(f"narrow card              head={stats['receipt_head']} agreement={stats['head_agreement']} "
      f"status={stats['compatibility']} band_total={stats['whole_band_wear_ticks']}")
for row in comparison["inner_gauges"]:
    print(f"  origin {row['origin']}: {row['before_ticks']} -> {row['after_ticks']} "
          f"wear={row['wear_ticks']} measured={row['measured_pair']}")
print("missing gauges:", comparison["missing_origin_gauges"])

print("\n== reload keeps the head choices ==")
saved = call(f"/api/workspaces/{ws}/results")["results"]
for item in saved:
    if item["operation"] == "relief-ledger":
        print("ledger head:", item["report"]["guidance"]["recorded_head"])

print("\n== verify gating ==")
for item in saved:
    if item["operation"] == "wear-receipt":
        detail = call(f"/api/results/{item['id']}")
        eligible = detail["review"]["eligibility"]
        print(f"{item['report']['decision']['status']:12} eligible={eligible['eligible']}  {eligible['reason'][:70]}")
