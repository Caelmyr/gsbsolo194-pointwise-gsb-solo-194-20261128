#!/usr/bin/env python3 -I
"""Read witness pixel colours back through the ReliefFolio API."""
import json
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, "/opt/pointwise-env/site-packages")

BASE = "http://127.0.0.1:8283"
POINTS = {"A": (152, 72), "B": (180, 72), "C": (152, 100), "D": (180, 100),
          "left": (159, 79), "right": (173, 93)}


def read_point(capture_id, x, y):
    query = urllib.parse.urlencode({"x": x, "y": y, "radius": 0})
    with urllib.request.urlopen(f"{BASE}/api/captures/{capture_id}/read?{query}", timeout=30) as response:
        return json.loads(response.read())


def main():
    state = json.load(open("/workspace/analysis/api_state.json", encoding="utf-8"))
    rows = {}
    for label, capture_id in (("original", state["original_capture"]), ("press", state["press_capture"])):
        print(f"--- {label} capture {capture_id} ---")
        rows[label] = {}
        for name, (x, y) in POINTS.items():
            observation = read_point(capture_id, x, y)
            rgb = tuple(observation["centre_rgb"])
            rows[label][name] = rgb
            print(f"  {name:6s} ({x},{y}) rgb={rgb} valid={observation['valid']}")
    with open("/workspace/analysis/pixel_readings.json", "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
