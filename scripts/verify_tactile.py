"""End-to-end checks for the tactile placement sheet, run against real PNGs."""
import io
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from relieffolio.frame import Frame, Scene
from relieffolio import tactile
from relieffolio.web import create_app

BOARD_PATH = sys.argv[1]
EXPECTED_RELIEF = int(sys.argv[2]) if len(sys.argv) > 2 else 16


def load_frame(path):
    image = Image.open(path).convert("RGB")
    rgb = np.asarray(image)
    scene = Scene.read({
        "name": "tactile board", "orientation": "upright", "light_mode": "reflected",
        "specimen_kind": "relief-stock", "specimen_part": "whole-specimen",
        "mm_per_pixel": 0.5,
    })
    return Frame(rgb, np.ones(rgb.shape[:2], dtype=bool), scene)


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("  ok -", message)


frame = load_frame(BOARD_PATH)
print("== decode ==")
board, relief, contacts = tactile.decode_board(frame, {"cell_px": 8})
check((board["rows"], board["cols"]) == (8, 8), "board decodes to 8x8 cells")
check(len(contacts) == 6, f"six coloured contacts, got {len(contacts)}")
check(len(relief) == EXPECTED_RELIEF, f"{EXPECTED_RELIEF} relief cells, got {len(relief)}")
check(len(board["empty_cells"]) == 64 - 6 - EXPECTED_RELIEF, "remaining cells are off-white empty")
check(len({tuple(c["rgb"]) for c in contacts}) == 6, "every contact colour is unique")

print("== candidate geometry ==")
per_contact = tactile.build_candidates(board, contacts, relief, 10)
contact_cells = {(c["y"], c["x"]) for c in contacts}
for contact, options in zip(contacts, per_contact):
    for cand in options:
        check(cand["lead_cells"] <= 10, "lead cap respected")
        (l, r), (l2, r2) = cand["cells"]
        check(r == r2 and l2 == l + 1 and 0 <= l and l2 < 8, "label is 2x1 inside board")
        check((r, l) not in contact_cells and (r, l2) not in contact_cells,
              "label never covers a contact")
        if cand["orientation"] == "horizontal":
            check(r == contact["y"], "horizontal label shares contact row")
        else:
            check(l <= contact["x"] <= l2, "vertical line column passes through label")
        check(not any((rr, cc) in contact_cells for cc, rr in cand["line_cells"]),
              "straightedge never crosses a contact")
        line_set = {(rr, cc) for cc, rr in cand["line_cells"]}
        label_set = {(r, l), (r, l2)}
        check(not (line_set & label_set), "line body never overlaps its own label")
        check(tuple(reversed(cand["entry"])) in label_set, "entry cell is a label cell")
        # cover count is computed on the actual board
        actual = sum(cell in relief for cell in ((r, l), (r, l2)))
        check(cand["covered_relief"] == actual, "relief cover counted from actual board cells")

print("== search and Pareto frontier ==")
frontier, nodes = tactile.search_frontier(per_contact, 2_000_000)
check(frontier == sorted(frontier, key=lambda z: (z[0], z[1])), "frontier sorted by line then cover")

# Independent brute-force enumeration written in this script, not the app.
all_costs = []
def brute(index, used_labels, used_lines, line_so_far, cover_so_far):
    if index == len(per_contact):
        all_costs.append((line_so_far, cover_so_far))
        return
    for cand in per_contact[index]:
        if cand["label_mask"] & used_labels or cand["label_mask"] & used_lines:
            continue
        if cand["line_mask"] & used_labels or cand["line_mask"] & used_lines:
            continue
        brute(index + 1, used_labels | cand["label_mask"], used_lines | cand["line_mask"],
              line_so_far + cand["line_length"], cover_so_far + cand["covered_relief"])

brute(0, 0, 0, 0, 0)
check(len(all_costs) > 0, f"brute force found {len(all_costs)} legal full placements")
brute_pairs = set(all_costs)
frontier_pairs = {(a, b) for a, b, _ in frontier}
for line_total, covered, _ in frontier:
    check((line_total, covered) in brute_pairs, "frontier costs correspond to real placements")
    for other_line, other_cover in all_costs:
        check(not (other_line <= line_total and other_cover <= covered
                   and (other_line, other_cover) != (line_total, covered)),
              f"plan ({line_total},{covered}) is not dominated")
for line_total, covered in all_costs:
    if (line_total, covered) not in frontier_pairs:
        check(any(a <= line_total and b <= covered and (a, b) != (line_total, covered)
                  for a, b, _ in frontier), "non-frontier plan is dominated")
exact = {(a, b) for a, b in all_costs if not any(
    oa <= a and ob <= b and (oa, ob) != (a, b) for oa, ob in all_costs)}
check(frontier_pairs == exact, "epsilon-constraint frontier equals the brute-force Pareto set")
check(min(a for a, b in all_costs) == frontier[0][0], "shortest line is represented")
check(min(b for a, b in all_costs) == min(b for a, b, _ in frontier), "minimum cover is represented")
check(len(frontier) >= 2, f"the board offers a real trade-off: {sorted(frontier_pairs)}")
print(f"   frontier: {sorted(frontier_pairs)}")

print("== full ledger handler ==")
report, arrays = tactile.tactile_ledger(frame, {"cell_px": 8, "max_lead_cells": 10})
check(arrays["main"].shape == frame.shape, "result plane matches frame grid")
check(set(arrays) == {"main", "support", "selection", "path", "relief"}, "expected output planes")
check(int(arrays["relief"].sum()) // 64 == EXPECTED_RELIEF, "relief plane marks the relief cells")
rec = report["recommended"]
check(report["statistics"]["pareto_plans"] == len(frontier), "report plan count matches frontier")
check(any(rec["line_total_cells"] == a and rec["covered_relief_cells"] == b
          for a, b, _ in frontier), "recommended plan is a frontier member")
for label in rec["labels"]:
    check(len(label["line_start"]) == 2 and len(label["line_end"]) == 2, "each label has line endpoints")
label_owner, line_owner = {}, {}
for label in rec["labels"]:
    owner = label["contact"]
    for cell in label["label_cells"]:
        check(tuple(cell) not in label_owner, "no two labels share a cell")
        label_owner[tuple(cell)] = owner
    for cell in label["straightedge_cells"][:-1]:
        check(tuple(cell) not in line_owner, "no two lines share a cell")
        line_owner[tuple(cell)] = owner
for label in rec["labels"]:
    for cell in label["straightedge_cells"][:-1]:
        check(label_owner.get(tuple(cell), label["contact"]) == label["contact"],
              "a line only enters its own family label")
check(sum(label["line_length_cells"] for label in rec["labels"]) == rec["line_total_cells"],
      "reported line total is the sum of per-label lengths")
check(sum(label["covered_relief_cells"] for label in rec["labels"]) == rec["covered_relief_cells"],
      "reported relief cover is the sum of per-label cover")
anchor = report["shortest_line_anchor"]
check(anchor["line_total_cells"] == frontier[0][0], "anchor is the shortest-line frontier plan")
if anchor["line_total_cells"] != rec["line_total_cells"] or \
        anchor["covered_relief_cells"] != rec["covered_relief_cells"]:
    delta_line = sum(m["line_length_change"] for m in report["trade_moves"])
    delta_cover = sum(m["relief_cover_change"] for m in report["trade_moves"])
    check(delta_line == rec["line_total_cells"] - anchor["line_total_cells"],
          "trade moves reconcile line cost")
    check(delta_cover == rec["covered_relief_cells"] - anchor["covered_relief_cells"],
          "trade moves reconcile relief cost")
    check(all(m["from_label_cells"] != m["to_label_cells"] for m in report["trade_moves"]),
          "each trade move names the moved label")
print(f"   anchor costs: line {anchor['line_total_cells']}, cover {anchor['covered_relief_cells']}")
print(f"   adopted costs: line {rec['line_total_cells']}, cover {rec['covered_relief_cells']}")

print("== lead cap trims the search ==")
tight_report, _ = tactile.tactile_ledger(frame, {"cell_px": 8, "max_lead_cells": 2})
check(tight_report["statistics"]["max_lead_cells"] == 2, "lead cap recorded")
check(all(label["lead_cells"] <= 2 for plan in tight_report["pareto_frontier"]
          for label in plan["labels"]), "no plan exceeds the per-line lead cap")
check(tight_report["statistics"]["pareto_plans"] <= report["statistics"]["pareto_plans"],
      "tighter lead cap cannot add plans")

print("== repeat: adopted placement reproduces costs ==")
guide = report["guidance"]
repeat_report, _ = tactile.tactile_repeat(frame, {"tactile_finding": guide})
check(repeat_report["decision"]["usable"] is True, "adopted placement revalidates as legal")
check(repeat_report["statistics"]["line_total_cells"] == rec["line_total_cells"], "repeat line total matches")
check(repeat_report["statistics"]["covered_relief_cells"] == rec["covered_relief_cells"],
      "repeat relief cover matches")
check(repeat_report["budget_comparison"]["acceptable_alternative"] is True, "within adopted budget")

print("== repeat: alternative legal placement ==")
alt = min(report["pareto_frontier"], key=lambda p: p["covered_relief_cells"])
loose = [{"contact": z["contact"], "row": z["label_row"], "left": z["label_left"]}
         for z in alt["labels"]]
alt_report, _ = tactile.tactile_repeat(frame, {"tactile_finding": guide, "loose_labels": loose})
check(alt_report["decision"]["usable"] is True, "alternative placement is legal")
check(alt_report["statistics"]["line_total_cells"] == alt["line_total_cells"], "alt line cost recomputed")
check(alt_report["statistics"]["covered_relief_cells"] == alt["covered_relief_cells"],
      "alt cover cost recomputed")
acceptable = (alt["line_total_cells"] <= rec["line_total_cells"]
              and alt["covered_relief_cells"] <= rec["covered_relief_cells"])
check(alt_report["budget_comparison"]["acceptable_alternative"] == acceptable,
      "budget acceptance follows both costs")
# a plan that is legal but worse on one cost is not auto-accepted
worse = max(report["pareto_frontier"], key=lambda p: p["line_total_cells"])
worse_loose = [{"contact": z["contact"], "row": z["label_row"], "left": z["label_left"]}
               for z in worse["labels"]]
worse_report, _ = tactile.tactile_repeat(frame, {"tactile_finding": guide, "loose_labels": worse_loose})
check(worse_report["decision"]["usable"] is True, "costlier plan remains geometrically legal")
check(worse_report["budget_comparison"]["acceptable_alternative"] is False,
      "legal but over-budget plan is flagged, not silently accepted")

print("== repeat: rule violations are pinpointed ==")
bad = [dict(item) for item in loose]
bad[0] = {"contact": bad[0]["contact"], "row": 99, "left": 0}
bad_report, _ = tactile.tactile_repeat(frame, {"tactile_finding": guide, "loose_labels": bad})
check(bad_report["decision"]["usable"] is False, "off-board label blocks verification")
check(bad_report["statistics"]["violation_count"] >= 1, "violation counted")
check(any("fit fully on the board" in v for v in bad_report["violations"]), "concrete off-board text")

bad2 = [dict(item) for item in loose]
bad2[0] = {"contact": bad2[0]["contact"], "row": bad2[1]["row"], "left": bad2[1]["left"]}
bad2_report, _ = tactile.tactile_repeat(frame, {"tactile_finding": guide, "loose_labels": bad2})
check(bad2_report["decision"]["usable"] is False, "duplicate label blocked")
check(any("overlap another label" in v or "cross another family" in v
          for v in bad2_report["violations"]), "overlap violation reported")

# A label in a row/column with no straightedge reach.
bad3 = [dict(item) for item in loose]
cx = contacts[0]["x"]
unreachable_left = 0 if cx > 2 else 6
bad3[0] = {"contact": bad3[0]["contact"], "row": (contacts[0]["y"] + 2) % 8,
           "left": unreachable_left}
bad3_report, _ = tactile.tactile_repeat(frame, {"tactile_finding": guide, "loose_labels": bad3})
check(bad3_report["decision"]["usable"] is False, "unreachable label blocked")
check(any("shares neither row nor contact column" in v for v in bad3_report["violations"]),
      "straightedge reachability explained")

print("== board identity guard ==")
changed = Frame(frame.rgb.copy(), frame.valid, frame.metadata)
# Recolour one whole cell, which a real swapped board would change.
r0, c0 = 0, 0
changed.rgb[r0 * 8:(r0 + 1) * 8, c0 * 8:(c0 + 1) * 8] = (200, 30, 30)
try:
    tactile.tactile_repeat(changed, {"tactile_finding": guide})
    raise AssertionError("changed board should be rejected")
except tactile.InputError as exc:
    check("no longer match" in str(exc), "board colour drift rejected")

print("== rendered board PNG ==")
png = tactile.rendered_board_png(board, rec["labels"], cell_pixels=16)
image = Image.open(io.BytesIO(png))
check(image.size == (128, 128), f"rendered PNG is upscaled 8x8 grid, got {image.size}")
labelled = rec["labels"][0]
c, r = labelled["label_cells"][0]
px = np.asarray(image)[r * 16 + 8, c * 16 + 8]
check(tuple(px) == tuple(labelled["contact_rgb"]), "applied label cell uses the real label colour")
contact0 = contacts[0]
px2 = np.asarray(image)[contact0["y"] * 16 + 8, contact0["x"] * 16 + 8]
check(tuple(px2) == tuple(contact0["rgb"]), "untouched contact colour preserved")
# an unlabelled empty cell keeps the original board colour
occupied = set()
for label in rec["labels"]:
    occupied |= {tuple(cell) for cell in label["label_cells"]}
    occupied |= {tuple(cell) for cell in label["straightedge_cells"]}
free_empty = next((c, r) for c, r in board["empty_cells"] if (c, r) not in occupied)
empty_c, empty_r = free_empty
px3 = np.asarray(image)[empty_r * 16 + 8, empty_c * 16 + 8]
check(tuple(px3) == tuple(board["board_rgb"][empty_r][empty_c]),
      "unlabelled cells stay identical to the original board")
# a line cell is visibly marked but not recoloured to a label colour
line_cell = next(iter(set(
    (c, r) for label in rec["labels"] for c, r in label["straightedge_cells"][1:-1]))
    if any(label["straightedge_cells"][1:-1] for label in rec["labels"]) else None, None)
if line_cell:
    c, r = line_cell
    px4 = np.asarray(image)[r * 16 + 8, c * 16 + 8]
    check(tuple(px4) != tuple(board["board_rgb"][r][c]), "straightedge cells are visibly marked")

print("== Flask API end to end ==")
app = create_app(data_root="/tmp/tactile_data/store")
client = app.test_client()
created = client.post("/api/workspaces", json={"title": "Tactile bench", "location": "Museum wing"})
check(created.status_code == 201, "workspace created")
workspace_id = created.get_json()["id"]
with open(BOARD_PATH, "rb") as stream:
    uploaded = client.post(
        f"/api/workspaces/{workspace_id}/captures",
        data={"photo": (stream, "board.png"), "name": "Tactile board B",
              "specimen_kind": "relief-stock",
              "orientation": "upright", "mm_per_pixel": "0.5"},
        content_type="multipart/form-data")
check(uploaded.status_code == 201, f"board capture uploaded: {uploaded.get_json()}")
capture_id = uploaded.get_json()["id"]
measure = client.post(f"/api/workspaces/{workspace_id}/measure", json={
    "operation": "tactile-ledger", "captures": [capture_id],
    "params": {"cell_px": 8, "max_lead_cells": 10}, "save": True})
check(measure.status_code == 201, f"ledger saved: {measure.get_json()}")
saved = measure.get_json()
result_id = saved["id"]
check(saved["report"]["statistics"]["contact_count"] == 6, "saved report holds six contacts")
board_png = client.get(f"/api/results/{result_id}/tactile-board.png?cell_pixels=16")
check(board_png.status_code == 200 and board_png.mimetype == "image/png", "tactile board PNG served")
check(Image.open(io.BytesIO(board_png.data)).size == (128, 128), "served board PNG size")
repeat = client.post(f"/api/workspaces/{workspace_id}/measure", json={
    "operation": "tactile-repeat", "captures": [capture_id],
    "params": {"tactile_finding": saved["report"]["guidance"], "loose_labels": loose}, "save": False})
check(repeat.status_code == 200, f"repeat API works: {repeat.get_json()}")
check(repeat.get_json()["report"]["decision"]["usable"] is True, "API repeat legal")
bad_save = client.post(f"/api/workspaces/{workspace_id}/measure", json={
    "operation": "tactile-repeat", "captures": [capture_id],
    "params": {"tactile_finding": saved["report"]["guidance"], "loose_labels": bad}, "save": True})
check(bad_save.status_code == 201, "illegal repeat still saved as evidence")
bad_id = bad_save.get_json()["id"]
review = client.post(f"/api/results/{bad_id}/review",
                     json={"status": "verified", "revision": 0, "reviewer": "QA", "note": ""})
check(review.status_code == 400, "verification refused for unusable placement")
ok_review = client.post(f"/api/results/{result_id}/review",
                        json={"status": "verified", "revision": 0, "reviewer": "QA", "note": ""})
check(ok_review.status_code == 201, "legal adopted sheet verifies")
reproduce = client.post(f"/api/results/{result_id}/reproduce", json={})
check(reproduce.status_code == 200 and reproduce.get_json()["match"] is True,
      "saved finding reproduces exactly from the original board")

print("== guidance round trip ==")
check(guide["grid"] == list(frame.shape), "guidance records the original raster")
check(guide["cell_px"] == 8 and guide["rows"] == 8 and guide["cols"] == 8, "guidance records cell geometry")
check(len(guide["adopted_placement"]) == 6, "guidance stores one adopted label per contact")
check(guide["adopted_costs"]["line_total_cells"] == rec["line_total_cells"], "guidance stores adopted line cost")
check(guide["adopted_costs"]["covered_relief_cells"] == rec["covered_relief_cells"],
      "guidance stores adopted cover cost")

print("\nALL TACTILE CHECKS PASSED")
