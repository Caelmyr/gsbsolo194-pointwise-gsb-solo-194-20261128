#!/usr/bin/env python3 -I
"""Record review decisions on the saved findings (idempotent)."""
import json
import sys
import urllib.error
import urllib.request

sys.path.insert(0, "/opt/pointwise-env/site-packages")

BASE = "http://127.0.0.1:8283"


def http_json(url, payload):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def main():
    state = json.load(open("/workspace/analysis/api_state.json", encoding="utf-8"))
    state["installed_finding"] = "853ce05d0f074291b8ebfd49dff261ad"
    reviews = [
        (state["ledger_finding"], "verified",
         "Original four-spot order saved; all sites A-D read original colour (48,46,44)."),
        (state["repeat_finding"], "note",
         "Same-grid Relief stock repeat bound to the saved ledger; coverage 1.0, grid 256x256 upright."),
        (state["installed_finding"], "verified",
         "Left press (159,79) signed off: A=6 ke, B=3 ke, C=3 ke from grey receipts; total 12 ke and "
         "Mx=My=0; each leg within 1..10 ke. Right press (173,93) untested and remains plan-only."),
    ]
    for result_id, decision, note in reviews:
        status, body = http_json(
            f"{BASE}/api/results/{result_id}/review",
            {"status": decision, "reviewer": "RLF", "note": note, "revision": 0})
        assert status == 201, (result_id, status, body)
        print(f"review {decision:8s}: {result_id} rev {body['record']['revision']}")

    with open("/workspace/analysis/api_state.json", "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, ensure_ascii=False)
    print("state updated:", json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
