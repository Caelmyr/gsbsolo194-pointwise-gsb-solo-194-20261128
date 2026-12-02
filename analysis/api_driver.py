#!/usr/bin/env python3 -I
"""Drive the ReliefFolio work card through its public HTTP API (stdlib only).

Steps:
1. Create a survey workspace for the embossed-plate three-leg order.
2. Upload the original order photo and the independent same-grid press photo,
   each with a full-detector support mask and registered metadata.
3. Run paper-ledger (Relief stock ledger) on the original photo and SAVE the
   finding, so the repeat stage can reopen the actually saved record.
"""
import io
import json
import sys
import uuid

sys.path.insert(0, "/opt/pointwise-env/site-packages")

import numpy as np
import urllib.request
from PIL import Image

BASE = "http://127.0.0.1:8283"
PHOTO_DIR = "/workspace/evidence_photos"
WINDOW = [[140, 61], [190, 111]]


def http_json(url, payload):
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def png_buffer(rgb):
    buffer = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def mask_buffer(shape):
    buffer = io.BytesIO()
    Image.fromarray(np.full(shape, 255, dtype=np.uint8), mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def multipart(fields, files):
    boundary = "----relieffolio-" + uuid.uuid4().hex
    chunks = []
    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        chunks.append(str(value).encode() + b"\r\n")
    for name, filename, content_type, data in files:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode()
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode())
        chunks.append(data + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), boundary


def post_capture(url, photo_name, metadata):
    with Image.open(f"{PHOTO_DIR}/{photo_name}") as image:
        rgb = np.asarray(image.convert("RGB"))
    body, boundary = multipart(
        metadata,
        [
            ("photo", photo_name, "image/png", png_buffer(rgb)),
            ("support", "support.png", "image/png", mask_buffer(rgb.shape[:2])),
        ],
    )
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def main():
    # 1. Workspace
    workspace = http_json(
        f"{BASE}/api/workspaces",
        {"title": "Embossed plate three-leg install order 194/21", "location": "Relief stock bench"},
    )
    ws_id = workspace["id"]
    print("workspace:", ws_id, workspace["title"])

    common = {
        "orientation": "upright",
        "light_mode": "reflected",
        "instrument": "H-14 calibrated discrete depth card",
        "specimen_part": "paper-patch",
        "mm_per_pixel": "1.0",
    }
    # 2. Captures
    original = post_capture(
        f"{BASE}/api/workspaces/{ws_id}/captures",
        "original_order.png",
        {**common, "name": "Original stock order - four candidate spots",
         "specimen_kind": "relief-stock",
         "notes": "Original window [140,61]-[190,111]; spots A-D at sample-card coordinates."},
    )
    press = post_capture(
        f"{BASE}/api/workspaces/{ws_id}/captures",
        "press_left.png",
        {**common, "name": "Independent same-grid left-press witness",
         "specimen_kind": "relief-stock",
         "notes": "Actual left press at (159,79); grey receipts on A,B,C; D retains original colour."},
    )
    print("captures:", original["id"], press["id"])
    print("grids equal:", (original["height"], original["width"]) == (press["height"], press["width"]))

    # 3. Relief stock ledger on the original photo, saved as a finding.
    finding = http_json(
        f"{BASE}/api/workspaces/{ws_id}/measure",
        {
            "operation": "paper-ledger",
            "captures": [original["id"]],
            "params": {"points": WINDOW, "paper_light_floor": 0.48},
            "save": True,
        },
    )
    print("saved finding:", finding["id"], finding["report"]["title"])
    print("guidance:", json.dumps(finding["report"]["guidance"], sort_keys=True))
    print("statistics:", json.dumps(finding["report"]["statistics"], sort_keys=True))

    out = {"workspace_id": ws_id, "original_capture": original["id"],
           "press_capture": press["id"], "ledger_finding": finding["id"],
           "guidance": finding["report"]["guidance"]}
    with open("/workspace/analysis/api_state.json", "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2, ensure_ascii=False)
    print("state written to /workspace/analysis/api_state.json")


if __name__ == "__main__":
    main()
