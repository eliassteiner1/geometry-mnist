"""Check: are a trained network's test errors the samples whose topology changed during scrambling?

The scrambling occasionally lets the chain pass through itself, which changes the knot type (~1.5% of samples, see
alexander.py). Such a sample keeps the label of the knot it started as, so a model can only get it "right" by
recognising the original knot from leftover resemblance, not from its actual topology.

1. Alexander polynomial of every test sample (full 1024 points), computed once and cached in
   results/checks/test_set_alexander.npz (~10k samples, a few minutes on all cores)
2. the network's test predictions, from the preset's checkpoint in results/
3. test samples split by topology (intact / changed) x prediction (correct / wrong), the changed samples by what they
   turned into, and the genuine mistakes (intact topology, wrong prediction) by (true, predicted) class

usage: python learning_experiments/checks/topology_of_errors.py [PRESET]     (default 03_03)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # learning_experiments/, for knotml_commons

from collections import Counter
from multiprocessing import Pool
from typing import Literal

import numpy as np
import torch
import tyro
from knotml_commons.data import LOG_DIR, RELAXED_PATH, class_names, load_dataset, make_prepare, trajectory_split
from knotml_commons.invariants import alexander_polynomial, poly_str
from knotml_commons.invariants import random_rotation_np as random_rotation
from knotml_commons.training import Logger, evaluate, load_checkpoint
from presets import PRESETS
from train import DEVICE, Args, build, checkpoint_path, resolve_config

CACHE = LOG_DIR / "checks" / "test_set_alexander.npz"


# ======================================================================================================================
# Alexander polynomials
# ======================================================================================================================


def polynomial_of_sample(job: tuple[int, np.ndarray]) -> str:
    """(sample index, points [n, 3]) -> Alexander polynomial as text. The projection direction is seeded with the
    sample index, so the cache is reproducible (any generic direction gives the same polynomial)."""
    sample, points = job
    rng = np.random.default_rng(sample)
    return poly_str(alexander_polynomial(points.astype(np.float64) @ random_rotation(rng))[0])


def test_set_polynomials(x: torch.Tensor, test_idx: torch.Tensor) -> np.ndarray:
    """Alexander polynomial (as text) of every test sample, from the cache if it matches the current test split"""
    if CACHE.exists():
        cached = np.load(CACHE)
        if np.array_equal(cached["test_idx"], test_idx.numpy()):
            return cached["polynomials"]
    print(f"computing the Alexander polynomial of {len(test_idx)} test samples (cached afterwards) ...")
    jobs = [(sample, x[sample].numpy()) for sample in test_idx.tolist()]
    with Pool() as pool:
        polynomials = np.array(pool.map(polynomial_of_sample, jobs, chunksize=64))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, test_idx=test_idx.numpy(), polynomials=polynomials)
    return polynomials


def base_polynomials(names: list[str]) -> dict[str, str]:
    """class name -> Alexander polynomial (as text) of its relaxed base knot"""
    rng = np.random.default_rng(0)
    base = {}
    for name in names:
        points = np.load(RELAXED_PATH / f"relaxed_{name}.npy").astype(np.float64)
        base[name] = poly_str(alexander_polynomial(points @ random_rotation(rng))[0])
    return base


# ======================================================================================================================
# network predictions
# ======================================================================================================================


@torch.no_grad()
def test_predictions(cfg: dict, x: torch.Tensor, y: torch.Tensor, test_idx: torch.Tensor) -> torch.Tensor:
    """predictions of the preset's trained checkpoint on the test set (as `train.py PRESET --eval` computes them)"""
    network, features, _ = build(cfg)
    network = network.to(DEVICE)
    network.load_state_dict(load_checkpoint(checkpoint_path(cfg["name"] + ".pt"), DEVICE)[0])
    prepare = make_prepare(features, cfg["n_pts"], cfg["noise"], cfg["center"], cfg["shuffle"])
    x, y, test_idx = x.to(DEVICE), y.to(DEVICE), test_idx.to(DEVICE)
    _, _, preds = evaluate(network, x, y, test_idx, prepare, cfg["eval_batch_size"])
    return preds.cpu()


# ======================================================================================================================
# report
# ======================================================================================================================


def log_topology_table(log, intact: np.ndarray, correct: np.ndarray) -> None:
    """counts of topology intact / changed x prediction correct / wrong"""
    log(f"{'':20s} {'correct':>8s} {'wrong':>8s} {'total':>8s} {'accuracy':>9s}")
    for label, rows in (("topology intact", intact), ("topology changed", ~intact), ("all", intact | ~intact)):
        n_right, n_total = int((correct & rows).sum()), int(rows.sum())
        log(f"{label:20s} {n_right:8d} {n_total - n_right:8d} {n_total:8d} {n_right / max(n_total, 1) * 100:8.2f}%")


def log_changed_samples(log, names, labels, preds, polynomials, intact, base) -> None:
    """the topology-changed samples grouped by (original class, new polynomial): how often the network still
    predicts the original class, and what else it predicts"""
    class_of_poly = {poly: name for name, poly in base.items()}
    groups = Counter((names[labels[k]], polynomials[k]) for k in np.flatnonzero(~intact))
    log(f"{'original':>8s}  {'became':38s} {'count':>5s} {'-> original':>11s}  other predictions")
    for (original, poly), count in groups.most_common():
        members = [k for k in np.flatnonzero(~intact) if names[labels[k]] == original and polynomials[k] == poly]
        n_original = sum(preds[k] == labels[k] for k in members)
        others = Counter(names[preds[k]] for k in members if preds[k] != labels[k])
        became = f"{poly} ({class_of_poly.get(poly, 'no class')})"
        others_text = ", ".join(f"{name} {n}x" for name, n in others.most_common()) or "-"
        log(f"{original:>8s}  {became:38s} {count:5d} {n_original:11d}  {others_text}")


def main(preset: tyro.conf.Positional[Literal[tuple(PRESETS)]] = "03_03") -> None:
    """Sort a trained network's test errors by whether the sample's topology changed.

    Args:
        preset: preset whose checkpoint is analysed (see presets.py); <its log name>.pt must exist in results/
    """
    cfg = resolve_config(Args(preset=preset))
    log = Logger(f"checks/topology_of_errors_{cfg['name']}")
    log(f"network: {cfg['name']}.pt")

    names = class_names()
    x, y, trajectory_ids = load_dataset()
    _, test_idx = trajectory_split(trajectory_ids)
    polynomials = test_set_polynomials(x, test_idx)
    base = base_polynomials(names)
    preds = test_predictions(cfg, x, y, test_idx).numpy()

    labels = y[test_idx].numpy()
    intact = np.array([polynomials[k] == base[names[labels[k]]] for k in range(len(labels))])
    correct = preds == labels

    log(f"\n--- {len(labels)} test samples: topology x prediction ---")
    log_topology_table(log, intact, correct)
    log("(the Alexander lookup gets exactly the intact samples right: the realistic ceiling for a topology classifier)")

    log("\n--- topology-changed samples by original class and new polynomial ---")
    log_changed_samples(log, names, labels, preds, polynomials, intact, base)

    log("\n--- genuine mistakes (topology intact, prediction wrong): true -> predicted ---")
    genuine = Counter((names[labels[k]], names[preds[k]]) for k in np.flatnonzero(intact & ~correct))
    for (true_name, pred_name), count in genuine.most_common():
        log(f"{count:5d}  {true_name} -> {pred_name}")
    n_genuine = sum(genuine.values())
    log(f"\n=> genuine mistakes: {n_genuine} / {len(labels)} = {n_genuine / len(labels) * 100:.2f}% of the test set")


if __name__ == "__main__":
    tyro.cli(main)
