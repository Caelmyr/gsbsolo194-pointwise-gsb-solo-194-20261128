#!/usr/bin/env python3 -I
"""Run Relief stock repeat against the actually saved ledger finding."""
import json
import sys
import urllib.error
import urllib.request

sys.path.insert(0, "/opt/pointwise-env/site-packages")

BASE = "http://127.0.0.1:8283"


def http_json(url, payload):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def main():
    state = json.load(open("/workspace/analysis/api_state.json", encoding="utf-8"))
    url = f"{BASE}/api/workspaces/{state['workspace_id']}/measure"
    payload = {
        "operation": "paper-repeat",
        "captures": [state["press_capture"]],
        "params": {"paper_finding": state["guidance"], "paper_light_floor": 0.48},
        "save": True,
    }
    status, body = http_json(url, payload)
    print("HTTP", status)
    if status == 201:
        print("repeat finding:", body["id"], body["report"]["title"])
        print("statistics:", json.dumps(body["report"]["statistics"], sort_keys=True))
        state["repeat_finding"] = body["id"]
        with open("/workspace/analysis/api_state.json", "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, ensure_ascii=False)
    else:
        print("error:", body)


if __name__ == "__main__":
    main()
