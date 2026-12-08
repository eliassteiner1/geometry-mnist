"""Check: how far do cheap *geometric* knot descriptors get?

Features per chain (256 pts, all rotation invariant):
  writhe, |writhe|, average crossing number (ACN), radius of gyration,
  ACN and writhe split into arc-distance bands (short / mid / long range self-entanglement)
Classifiers: logistic regression and a small MLP on standardized features.

Expectation: all 10 knots are amphichiral 10-crossing knots -> writhe is ~0 on average for every class, so writhe
should be nearly useless; ACN correlates with complexity but all classes have the same crossing number.

usage: python learning_experiments/checks/writhe_acn.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # learning_experiments/, for knotml_commons

import torch
import torch.nn as nn
import torch.nn.functional as F
from knotml_commons.data import class_names, load_dataset, trajectory_split
from knotml_commons.features import gauss_pair_matrix
from knotml_commons.training import Logger, confusion_matrix, format_confusion

DEVICE = "cuda"
N_PTS = 256
ARC_BANDS = [(0.0, 0.05), (0.05, 0.15), (0.15, 0.30), (0.30, 0.51)]  # along-chain distance, fraction of the length
FEATURE_NAMES = (
    ["writhe", "|writhe|", "ACN", "Rg"]
    + [f"ACN_b{band}" for band in range(len(ARC_BANDS))]
    + [f"Wr_b{band}" for band in range(len(ARC_BANDS))]
)
FEATURE_SUBSETS = {  # column indices into FEATURE_NAMES
    "writhe only": [0, 1],
    "ACN only": [2],
    "writhe+ACN+Rg": [0, 1, 2, 3],
    "all (incl. arc bands)": list(range(len(FEATURE_NAMES))),
}


def radius_of_gyration(x: torch.Tensor) -> torch.Tensor:
    """[b, n, 3] -> [b] root mean square distance from the centre"""
    return (x - x.mean(1, keepdim=True)).norm(dim=-1).pow(2).mean(1).sqrt()


@torch.no_grad()
def compute_features(x: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
    """[N, n, 3] chains -> [N, len(FEATURE_NAMES)]"""
    n = x.shape[1]
    idx = torch.arange(n, device=DEVICE)
    index_gap = (idx[:, None] - idx[None]).abs()
    arc_distance = torch.minimum(index_gap, n - index_gap).float() / n  # in units of the total length
    band_masks = [(arc_distance >= lo) & (arc_distance < hi) for lo, hi in ARC_BANDS]
    features = []
    for start in range(0, len(x), chunk_size):
        chains = x[start : start + chunk_size].to(DEVICE)
        gauss = gauss_pair_matrix(chains)  # sum = writhe, sum of |.| = ACN
        writhe = gauss.sum((1, 2))
        acn = gauss.abs().sum((1, 2))
        band_acn = [(gauss.abs() * mask).sum((1, 2)) for mask in band_masks]
        band_writhe = [(gauss * mask).sum((1, 2)) for mask in band_masks]
        features.append(
            torch.stack([writhe, writhe.abs(), acn, radius_of_gyration(chains), *band_acn, *band_writhe], 1)
        )
    return torch.cat(features)


def fit(model, x_train, y_train, x_test, y_test, steps=3000, lr=3e-3, weight_decay=1e-4):
    """full-batch AdamW -> (train accuracy, test accuracy, test predictions)"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        loss = F.cross_entropy(model(x_train), y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        pred_train, pred_test = model(x_train).argmax(1), model(x_test).argmax(1)
    return (pred_train == y_train).float().mean().item(), (pred_test == y_test).float().mean().item(), pred_test


def log_class_means(log, features: torch.Tensor, y: torch.Tensor, names: list[str]) -> None:
    """mean ± std of the first 4 features per class"""
    log("\nper-class feature means (± std):")
    log(f"{'class':<8}" + "".join(f"{name:>16}" for name in FEATURE_NAMES[:4]))
    for class_idx, name in enumerate(names):
        of_class = features[y == class_idx]
        means, stds = of_class.mean(0)[:4].tolist(), of_class.std(0)[:4].tolist()
        log(f"{name:<8}" + "".join(f"{m:>9.3f}±{s:<6.3f}" for m, s in zip(means, stds, strict=True)))


def main() -> None:
    torch.manual_seed(0)
    log = Logger("checks/writhe_acn")
    names = class_names()
    x, y, trajectory_ids = load_dataset(N_PTS)
    train_idx, test_idx = trajectory_split(trajectory_ids)
    log(f"computing features for {len(x)} chains at {N_PTS} pts ...")
    features = compute_features(x)
    y = y.to(DEVICE)
    log_class_means(log, features, y, names)

    # standardise with the training statistics
    standardized = (features - features[train_idx].mean(0)) / features[train_idx].std(0)

    log("\nclassifier accuracies (train / test), chance = 10%")
    last_mlp_preds = None
    for subset_name, columns in FEATURE_SUBSETS.items():
        x_train, x_test = standardized[train_idx][:, columns], standardized[test_idx][:, columns]
        linear = nn.Linear(len(columns), 10).to(DEVICE)
        acc_linear = fit(linear, x_train, y[train_idx], x_test, y[test_idx])
        mlp = nn.Sequential(
            nn.Linear(len(columns), 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 10)
        ).to(DEVICE)
        acc_mlp = fit(mlp, x_train, y[train_idx], x_test, y[test_idx])
        log(
            f"  {subset_name:<24} logreg {acc_linear[0] * 100:5.1f} / {acc_linear[1] * 100:5.1f}%"
            f"   mlp {acc_mlp[0] * 100:5.1f} / {acc_mlp[1] * 100:5.1f}%"
        )
        last_mlp_preds = acc_mlp[2]  # the last subset uses all features

    log("\nconfusion (MLP, all features, test):")
    log(format_confusion(confusion_matrix(last_mlp_preds, y[test_idx]).cpu(), names))
    log(f"\nlog written to {log.path}")


if __name__ == "__main__":
    main()
