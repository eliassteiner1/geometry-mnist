"""Check: why does test accuracy drop with the position in the trajectory (save index)?

Two competing explanations, measured per save index (0 .. 38, each save = 128 trajectories x 10 classes):
  1. shape persistence: correlation of each sample with its OWN base knot vs. with ANOTHER class's base knot
     (the latter is the noise floor of the max-over-shifts correlation, it cannot contain real memory)
  2. non-stationary difficulty: does the conformation statistics drift (ACN = tangledness, |writhe|, Rg)?

usage: python learning_experiments/checks/save_index_drift.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # learning_experiments/, for knotml_commons

import numpy as np
import torch
from knotml_commons.data import RELAXED_PATH, class_names, load_dataset, save_index
from knotml_commons.features import gauss_pair_matrix
from knotml_commons.training import Logger

from geometry_mnist.diagnostics.decorrelation import shape_correlation

DEVICE = "cuda"
CHUNK_SIZE = 500


def load_base_knots(names: list[str]) -> torch.Tensor:
    """[10, 1024, 3] relaxed base knots, centred like the samples were before scrambling"""
    base = torch.stack(
        [torch.as_tensor(np.load(RELAXED_PATH / f"relaxed_{name}.npy"), dtype=torch.float32) for name in names]
    )
    return base - base.mean(1, keepdim=True)


@torch.no_grad()
def per_sample_statistics(x: torch.Tensor, y: torch.Tensor, base: torch.Tensor) -> dict[str, torch.Tensor]:
    """correlation with the own / another class's base knot, ACN, writhe and Rg of every sample"""
    stats = {key: torch.empty(len(x)) for key in ("corr_own", "corr_other", "acn", "writhe", "rg")}
    for start in range(0, len(x), CHUNK_SIZE):
        part = slice(start, start + CHUNK_SIZE)
        chains, labels = x[part].to(DEVICE), y[part]
        own_base = base[labels].to(DEVICE)
        other_base = base[(labels + 1) % len(base)].to(DEVICE)  # the next class's base knot
        stats["corr_own"][part] = shape_correlation(own_base, chains, max_shift=512, shift_step=4).float().cpu()
        stats["corr_other"][part] = shape_correlation(other_base, chains, max_shift=512, shift_step=4).float().cpu()
        gauss = gauss_pair_matrix(chains[:, ::4])  # 256 pts
        stats["acn"][part] = gauss.abs().sum((1, 2)).cpu()
        stats["writhe"][part] = gauss.sum((1, 2)).cpu()
        stats["rg"][part] = (chains - chains.mean(1, keepdim=True)).norm(dim=-1).pow(2).mean(1).sqrt().cpu()
    return stats


def main() -> None:
    log = Logger("checks/save_index_drift")
    names = class_names()
    x, y, _ = load_dataset()
    saves = save_index(torch.arange(len(x)))  # 0 .. 39 (the last one partial)
    stats = per_sample_statistics(x, y, load_base_knots(names))
    corr_gap = stats["corr_own"] - stats["corr_other"]  # > 0: the sample still resembles its base knot

    log("per save index (mean over 10 classes x 128 trajectories)")
    log(
        f"{'save':>4} | {'corr own base':>13} | {'corr OTHER base':>15} | {'diff':>6} | "
        f"{'ACN':>6} | {'|Wr|':>5} | {'Rg':>7}"
    )
    for save in range(int(saves.max()) + 1):
        at_save = saves == save
        log(
            f"{save:>4} | {stats['corr_own'][at_save].mean():13.3f} | {stats['corr_other'][at_save].mean():15.3f} | "
            f"{corr_gap[at_save].mean():+6.3f} | {stats['acn'][at_save].mean():6.2f} | "
            f"{stats['writhe'][at_save].abs().mean():5.2f} | {stats['rg'][at_save].mean():.5f}"
        )

    log("\nper class, early (saves 0-6) vs late (31-38): corr own - corr other")
    early, late = saves <= 6, saves >= 31
    for class_idx, name in enumerate(names):
        of_class = y == class_idx
        log(f"  {name}: early {corr_gap[of_class & early].mean():+.3f}  late {corr_gap[of_class & late].mean():+.3f}")


if __name__ == "__main__":
    main()
