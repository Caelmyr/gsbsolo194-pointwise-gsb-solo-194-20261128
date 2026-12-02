#!/usr/bin/env python3 -I
"""Rigid-plate three-leg static balance analysis for the embossed plate work card.

Model: a horizontal plate supported only by three vertical legs (upward forces
f_i, 1..10 ke each), loaded by one vertical downward press of 12 ke at a single
press point. Equilibrium of vertical force and moments about both pixel axes:

    sum f_i = 12
    sum f_i * x_i = 12 * x_p
    sum f_i * y_i = 12 * y_p

Pixel coordinates are used directly because every distance shares the same
original ruler (mm_per_pixel cancels in the moment balance).
"""
from itertools import combinations
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")

LEGS = {
    "A": (152, 72),
    "B": (180, 72),
    "C": (152, 100),
    "D": (180, 100),
}
PRESSES = {"left L": (159, 79), "right R": (173, 93)}
LOAD = 12
MINF, MAXF = 1, 10
EPS = 1e-9


def leg_forces(triplet, press):
    """Solve the 3x3 equilibrium system; return forces keyed by leg name."""
    names = list(triplet)
    coords = [LEGS[n] for n in names]
    px, py = press
    # Rows: force sum, x-moment sum, y-moment sum.
    mat = [
        [1.0, 1.0, 1.0],
        [float(coords[0][0]), float(coords[1][0]), float(coords[2][0])],
        [float(coords[0][1]), float(coords[1][1]), float(coords[2][1])],
    ]
    rhs = [float(LOAD), LOAD * px, LOAD * py]
    det = determinant(mat)
    if abs(det) < EPS:
        return None
    forces = {}
    for col in range(3):
        replaced = [row[:] for row in mat]
        for row in range(3):
            replaced[row][col] = rhs[row]
        forces[names[col]] = determinant(replaced) / det
    return forces


def determinant(mat):
    return (
        mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
        - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
        + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0])
    )


def check(triplet, press):
    forces = leg_forces(triplet, press)
    if forces is None:
        return None, "collinear support (singular)"
    legal = all(MINF - EPS <= f <= MAXF + EPS for f in forces.values())
    # Independent residual check of all three equilibrium equations.
    px, py = press
    sum_f = sum(forces.values())
    mx = sum(f * LEGS[n][0] for n, f in forces.items()) - LOAD * px
    my = sum(f * LEGS[n][1] for n, f in forces.items()) - LOAD * py
    residual = max(abs(sum_f - LOAD), abs(mx), abs(my))
    rounded = {n: round(f, 6) for n, f in forces.items()}
    return (rounded, legal, residual), "ok"


def main():
    print(f"Work card press load: {LOAD} ke vertical, leg limit {MINF}..{MAXF} ke\n")
    viable = {}
    for triplet in combinations(LEGS, 3):
        name = "".join(triplet)
        print(f"=== Installed legs {name} ===")
        for press_name, press in PRESSES.items():
            result, status = check(triplet, press)
            if status != "ok":
                print(f"  {press_name:8s}: {status}")
                continue
            forces, legal, residual = result
            verdict = "LEGAL" if legal else "REJECT (force out of 1..10)"
            print(
                f"  {press_name:8s} at {press}: forces={forces} "
                f"sum={sum(forces.values()):.4f} residual={residual:.2e} -> {verdict}"
            )
            if legal:
                viable.setdefault(name, []).append(press_name.strip())
        print()
    print("=== Summary: triplets with every leg in 1..10 ke ===")
    for name, presses in viable.items():
        print(f"  {name}: {presses}")
    both = [name for name, presses in viable.items() if len(presses) == 2]
    print("\nTriplet legal at BOTH stations:", both or "none")


if __name__ == "__main__":
    main()
