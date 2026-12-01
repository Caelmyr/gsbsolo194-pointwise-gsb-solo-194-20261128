# gsb_solo_194_18 — Relief stock ledger / repeat job

Generated deterministically by `scripts/relief_stock_194.py`
(run: `PYTHONPATH=/opt/pointwise-env/site-packages python3 -s scripts/relief_stock_194.py all`).

## Plate and conventions

2 rows × 7 columns; cell centers start at x = 14 px with a 10 px pitch,
y = 18 (row A, top) and y = 38 (row B, bottom). Depths are integer ticks 0..7.

The camera original only carries gray codes for the phase `depth mod 4`:
32 → 0, 96 → 1, 160 → 2, 224 → 3. Absolute depths need the single datum
A1 = 4 ticks measured on site. That origin depth is reused, unchanged, by
every segment and both ruler mountings.

## Adopted self-consistent depth map (inferred, never written into the original)

```
        c1 c2 c3 c4 c5 c6 c7
 A(y18)  4  5  4  5  4  5  6
 B(y38)  6  6  7  6  5  4  3
```

Walk rule: a continuous ruler walk may only cross an adjacent bridge whose
absolute depth difference is ≤ 1 tick. The three broken steps are:

| edge  | kind                | abs step | repeat bridge photo |
|-------|---------------------|----------|---------------------|
| A1-B1 | left outer end      | 2        | photographed        |
| A3-B3 | non-protected ridge | 3        | photographed        |
| A7-B7 | right outer end     | 3        | **missed**          |

All horizontal steps are walkable (the B1-B2 step is a zero-tick step), and
the three protected thin ridges on columns 2, 4, 6 each differ by one tick
and stay walkable top-to-bottom.

## Signed measurement order (every run with ≥ one step)

- S1: top side A1-A7 (one breath, 6 steps)
- S2a: bottom side B1-B6 under mounting 1 (5 steps)
- S2b: bottom side B6-B7 under mounting 2 (1 step)
- S3: thin ridge column 2, A2-B2
- S4: thin ridge column 4, A4-B4
- S5: thin ridge column 6, A6-B6

The two outer ends are broken steps, so they produce no continuous segment;
they are listed separately for the joiner's bridge measurement.

## Mountings and per-process acceptance scope

- Mounting 1: datum A1 = 4, no re-zero. Scope S1, S2a, S3, S4, S5.
- Mounting 2: same origin convention (no new datum); the ruler frame stops
  only at the original B6 grid center and is re-zeroed there. Scope S2b.

The bottom side B1-B7 is physically walkable in one breath, but signing it as
one receipt would let any unverified tail hold up every fully evidenced cell.
The split at B6 costs one extra setup yet lets the two processes accept
separately; the whole bottom side is still not released while S2b is pending.
The arrangement and the acceptance scopes live in `measurement_order.json`,
so after the repeat no process may be re-cut.

## Files

- `original_page.png` — camera original, gray codes only (no inferred depths).
- `repeat_bridge_page.png` — independent bridge-ruler repeat; three rows at
  y = 14, 30, 46; code = 16 + 32 × measured absolute step; code 0 (MISS)
  means the ruler was not photographed.
- `measurement_order.json` — adopted depth map, broken steps, signed
  segments, mountings, handoff and acceptance rules (inferred values kept
  separate from the camera original).
- `repeat_review.json` — segment-by-segment verify / pending / mismatch
  adjudication against the actual photographed rulers.

## Repeat outcome in this job

The photographed A4-A5 bridge says two ticks while the order says one; no
whole-plate depth map fits every photographed ruler. The contradicting bridge
only poisons the segment containing it (S1 → mismatch). Missing rulers stay
outstanding; alternative real-ruler loops back to the datum are used where
they uniquely restore the order. Outcome: S2a, S3, S4, S5 verified and
released to process 1; S1 mismatch; S2b pending (B6-B7 ruler missing), which
also holds the whole one-breath bottom side; mounting 2 receives nothing yet.
