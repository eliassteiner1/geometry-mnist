"""Check: is the chain (and therefore the knot type) recoverable from the UNORDERED point cloud?

For unordered-point networks the task is only well-posed if neighbours along the chain can be told apart from
points on other strands. Test per resolution: for every point, are its 2 nearest neighbours in space exactly its
2 chain neighbours? A chain is "recoverable" if this holds for all points (then the 2-NN graph IS the chain).
Also reports the ratio (closest point on another strand) / (chain spacing) as a safety margin.

usage: python learning_experiments/checks/chain_recoverability.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # learning_experiments/, for knotml_commons

import torch
from knotml_commons.data import load_dataset
from knotml_commons.training import Logger

DEVICE = "cuda"
N_CHAINS = 2000


def check_resolution(chains: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """chains [b, n, 3] -> (is_ok [b, n]: the 2 nearest points are the 2 chain neighbours,
    margin [b]: closest point on another strand / mean spacing along the chain)"""
    n = chains.shape[1]
    dist = torch.cdist(chains, chains)
    dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))  # a point is not its own neighbour
    two_nearest = dist.topk(2, largest=False).indices.sort(-1).values  # [b, n, 2]
    idx = torch.arange(n, device=DEVICE)
    chain_neighbours = torch.stack([(idx - 1) % n, (idx + 1) % n], -1).sort(-1).values
    is_ok = (two_nearest == chain_neighbours).all(-1)
    # "another strand": at least 2 tube diameters (= 0.02 of the length) away along the chain
    index_gap = (idx[:, None] - idx[None]).abs()
    other_strand = torch.minimum(index_gap, n - index_gap) >= max(3, round(0.02 * n))
    closest_other_strand = dist.masked_fill(~other_strand, float("inf")).amin((1, 2))
    spacing = (chains - chains.roll(1, 1)).norm(dim=-1).mean(1)
    return is_ok, closest_other_strand / spacing


def main() -> None:
    log = Logger("checks/chain_recoverability")
    x, _, _ = load_dataset()
    generator = torch.Generator().manual_seed(0)
    sample = x[torch.randperm(len(x), generator=generator)[:N_CHAINS]].to(DEVICE)

    log(f"{'n_pts':>6} | {'points ok':>9} | {'chains fully recoverable':>24} | other strand / spacing (median, min)")
    for n in [128, 256, 512, 1024]:
        is_ok, margin = check_resolution(sample[:, :: 1024 // n])
        log(
            f"{n:>6} | {is_ok.float().mean() * 100:8.2f}% | {is_ok.all(1).float().mean() * 100:23.1f}% | "
            f"{margin.median():12.2f}, {margin.min():.2f}"
        )


if __name__ == "__main__":
    main()
