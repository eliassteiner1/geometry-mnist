"""Check (of stage01_ver01): are the Gauss-map CNN's test errors the samples whose topology changed?

For every misclassified test sample (plus an equally sized random set of correctly classified ones) compute the
Alexander polynomial and compare it to the base polynomials of the true and the predicted class.

usage: python learning_experiments/checks/gaussmap_cnn_errors.py
(needs learning_experiments/results/stage01_ver01_gaussmap_cnn_n128_w48.pt, written by stage01_ver01)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # learning_experiments/, for knotml_commons

from collections import Counter

import numpy as np
import torch
from knotml_commons.data import LOG_DIR, RELAXED_PATH, class_names, load_dataset, make_prepare, trajectory_split
from knotml_commons.features import feature_dims, gauss_image
from knotml_commons.invariants import alexander_polynomial, poly_str
from knotml_commons.invariants import random_rotation_np as random_rotation
from knotml_commons.training import Logger
from networks import GaussMapCNN

DEVICE = "cuda"
CHECKPOINT = "stage01_ver01_gaussmap_cnn_n128_w48.pt"
INTACT = "topology intact (Δ == true class)"


@torch.no_grad()
def cnn_predictions(x: torch.Tensor, test_idx: torch.Tensor) -> torch.Tensor:
    """test-set predictions of the trained stage01_ver01 CNN"""
    network = GaussMapCNN(feature_dims(gauss_image, 128)).to(DEVICE).to(memory_format=torch.channels_last)
    network.load_state_dict(torch.load(LOG_DIR / CHECKPOINT))
    network.eval()
    prepare = make_prepare(gauss_image, 128, center=False)  # as stage01_ver01 was trained
    preds = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(test_idx), 256):
            batch = x[test_idx[start : start + 256]].to(DEVICE)
            preds.append(network(prepare(batch, False)).argmax(1).cpu())
    return torch.cat(preds)


def log_categories(log, categories: Counter) -> None:
    for category, count in categories.most_common():
        log(f"{count:5d}  {category}")


def main() -> None:
    log = Logger("checks/gaussmap_cnn_errors")
    names = class_names()
    x, y, trajectory_ids = load_dataset()
    _, test_idx = trajectory_split(trajectory_ids)
    preds = cnn_predictions(x, test_idx)
    wrong = (preds != y[test_idx]).nonzero().squeeze(1)
    log(f"test acc {(1 - len(wrong) / len(test_idx)) * 100:.2f}% -> {len(wrong)} errors")

    rng = np.random.default_rng(0)
    base = {}
    for name in names:
        points = np.load(RELAXED_PATH / f"relaxed_{name}.npy").astype(np.float64)
        base[name] = alexander_polynomial(points @ random_rotation(rng))[0]
    class_of_poly = {poly: name for name, poly in base.items()}

    def categorize(k: int) -> str:
        """k-th test sample -> what happened to its topology"""
        sample = test_idx[k].item()
        poly, _ = alexander_polynomial(x[sample].double().numpy() @ random_rotation(rng))
        true_name, pred_name = names[y[sample]], names[preds[k]]
        if poly == base[true_name]:
            return INTACT
        if poly == base[pred_name]:
            return "topology changed INTO predicted class"
        if poly in class_of_poly:
            return f"changed to other class {class_of_poly[poly]}"
        return f"topology changed to non-class knot {poly_str(poly)}"

    log("\n--- misclassified samples ---")
    wrong_categories = Counter(categorize(k) for k in wrong.tolist())
    log_categories(log, wrong_categories)

    right = (preds == y[test_idx]).nonzero().squeeze(1)
    control = right[torch.randperm(len(right), generator=torch.Generator().manual_seed(0))[: len(wrong)]]
    log(f"\n--- {len(control)} random correctly classified samples (control) ---")
    log_categories(log, Counter(categorize(k) for k in control.tolist()))

    n_genuine = wrong_categories.get(INTACT, 0)
    log(
        f"\n=> errors with intact topology (genuine model mistakes): {n_genuine} / {len(test_idx)} "
        f"= {n_genuine / len(test_idx) * 100:.2f}% of the test set"
    )


if __name__ == "__main__":
    main()
