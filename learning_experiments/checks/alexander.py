"""Check: exact topological invariant (Alexander polynomial) for every class.

Answers:
  1. do the 10 base knots actually have distinct Alexander polynomials?  (can a perfect invariant separate them?)
  2. does the scrambling preserve the knot type?                          (fraction of samples whose poly == base poly)
  3. is the 1024 -> 128 point downsampling (used by the networks) topology preserving?
How the polynomial is computed: see knotml_commons/invariants.py.

usage: python learning_experiments/checks/alexander.py [--n-per-class 300]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # learning_experiments/, for knotml_commons

import time
from collections import Counter

import numpy as np
import torch
import tyro
from knotml_commons.data import (
    N_TRAJECTORIES,
    RELAXED_PATH,
    SAMPLES_PER_CLASS,
    class_files,
    class_names,
    trajectory_split,
)
from knotml_commons.invariants import alexander_polynomial, poly_str
from knotml_commons.invariants import random_rotation_np as random_rotation
from knotml_commons.training import Logger


def self_test() -> None:
    """known polynomials of the unknot, trefoil and figure-eight knot, in 3 random projections each"""
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    unknot = np.stack([np.cos(t), np.sin(t), 0.3 * np.sin(5 * t)], 1)
    trefoil = np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)], 1)
    figure_eight = np.stack(
        [(2 + np.cos(2 * t)) * np.cos(3 * t), (2 + np.cos(2 * t)) * np.sin(3 * t), np.sin(4 * t)], 1
    )
    rng = np.random.default_rng(0)
    for name, curve, expected in [
        ("unknot", unknot, (1,)),
        ("trefoil", trefoil, (1, -1, 1)),
        ("figure-eight", figure_eight, (1, -3, 1)),
    ]:
        for _ in range(3):
            got, _ = alexander_polynomial(curve @ random_rotation(rng))
            assert got == expected, f"{name}: got {got}, expected {expected}"
    print("self test passed (unknot, trefoil, figure-eight)")


def determinant_of_knot(coefs: tuple[int, ...]) -> int:
    """knot determinant |Delta(-1)|, a classic quick invariant"""
    return abs(sum(v * (-1) ** power for power, v in enumerate(coefs)))


def base_polynomials(log, names: list[str], rng) -> dict[str, tuple[int, ...]]:
    """polynomial of every relaxed base knot; 3 projections must agree"""
    log("=" * 100, "\nbase (relaxed) knots, 3 random projections each")
    base = {}
    for name in names:
        points = np.load(RELAXED_PATH / f"relaxed_{name}.npy").astype(np.float64)
        results = [alexander_polynomial(points @ random_rotation(rng)) for _ in range(3)]
        assert len({poly for poly, _ in results}) == 1, f"projection disagreement for base {name}: {results}"
        base[name], n_crossings = results[0]
        log(f"{name}: det={determinant_of_knot(base[name]):4d}  crossings~{n_crossings:3d}  Δ={poly_str(base[name])}")
    collisions = [(a, b) for ia, a in enumerate(names) for b in names[ia + 1 :] if base[a] == base[b]]
    log("collisions between base knots:", collisions or "none -> Alexander poly separates all 10 classes")
    return base


def invariant_score(poly: tuple[int, ...], true_class: int, classes_of_poly: dict) -> float:
    """'classifier' that predicts the class(es) whose base polynomial equals the sample's.
    1 / (number of such classes) if the true class is among them, else 0."""
    candidates = classes_of_poly.get(poly, [])
    return (1 / len(candidates)) if true_class in candidates else 0.0


def main(n_per_class: int = 300) -> None:
    """Alexander polynomial check.

    Args:
        n_per_class: scrambled test samples per class (each costs 3 projections)
    """
    self_test()
    log = Logger("checks/alexander")
    rng = np.random.default_rng(0)
    names = class_names()
    base = base_polynomials(log, names, rng)
    classes_of_poly: dict[tuple, list[int]] = {}
    for class_idx, name in enumerate(names):
        classes_of_poly.setdefault(base[name], []).append(class_idx)

    # scrambled samples from the test trajectories, so the numbers are comparable to the networks' test sets
    _, test_idx = trajectory_split(torch.arange(SAMPLES_PER_CLASS) % N_TRAJECTORIES)
    log("=" * 100, f"\nscrambled samples: {n_per_class} per class from held-out trajectories, full 1024 pts + 128 pts")
    total_score_1024, total_score_128, total = 0.0, 0.0, 0
    start_time = time.time()
    for class_idx, file in enumerate(class_files()):
        name = names[class_idx]
        chains = np.load(file, mmap_mode="r")
        sample_idx = rng.choice(test_idx.numpy(), size=min(n_per_class, len(test_idx)), replace=False)
        match_1024, match_128, projections_agree, n_crossings = 0, 0, 0, []
        seen = Counter()
        score_1024, score_128 = 0.0, 0.0
        for k in sample_idx:
            points = np.asarray(chains[k], dtype=np.float64)
            rotation1, rotation2 = random_rotation(rng), random_rotation(rng)
            poly1, crossings1 = alexander_polynomial(points @ rotation1)
            poly2, _ = alexander_polynomial(points @ rotation2)  # a second projection, as a consistency check
            poly128, _ = alexander_polynomial(points[::8] @ rotation1)
            projections_agree += poly1 == poly2
            match_1024 += poly1 == base[name]
            match_128 += poly128 == base[name]
            n_crossings.append(crossings1)
            seen[poly1] += 1
            score_1024 += invariant_score(poly1, class_idx, classes_of_poly)
            score_128 += invariant_score(poly128, class_idx, classes_of_poly)
        n = len(sample_idx)
        total += n
        total_score_1024 += score_1024
        total_score_128 += score_128
        log(
            f"{name}: Δ==base {match_1024 / n * 100:5.1f}% (128pts: {match_128 / n * 100:5.1f}%) | "
            f"2 projections agree {projections_agree / n * 100:5.1f}% | proj. crossings median "
            f"{int(np.median(n_crossings))} | {time.time() - start_time:.0f}s"
        )
        others = [(poly, count) for poly, count in seen.most_common() if poly != base[name]][:3]
        for poly, count in others:
            owners = [names[c] for c in classes_of_poly.get(poly, [])]
            log(f"      other Δ seen {count:3d}x: {poly_str(poly)}  (= base of {owners or 'no class'})")

    log("=" * 100)
    log(f"invariant 'classifier' accuracy (1024 pts): {total_score_1024 / total * 100:.2f}%")
    log(f"invariant 'classifier' accuracy (128 pts):  {total_score_128 / total * 100:.2f}%")
    log(f"log written to {log.path}")


if __name__ == "__main__":
    tyro.cli(main)
