""" per-chain quality stats: strand separation, kinks, link uniformity, size """

import torch

from geometry_mnist.knotscramble.chain import _calc_cos_phi_batched, _calc_distances_squared_batched


def min_strandsep(pts_batch: torch.Tensor, far_pairs_mask: torch.Tensor) -> torch.Tensor:
    """ smallest distance between points that are far apart along the chain -> [b, ] """

    dist_squared = _calc_distances_squared_batched(pts_batch)
    return dist_squared[:, far_pairs_mask].amin(dim=1).sqrt()

def max_turning_angle_deg(pts_batch: torch.Tensor) -> torch.Tensor:
    """ sharpest angle between successive links per chain in degrees -> [b, ] """

    min_cos_phi = _calc_cos_phi_batched(pts_batch).amin(dim=1)
    return torch.rad2deg(torch.acos(min_cos_phi.clamp(-1, 1))) # clamp: rounding can push cos slightly past +-1 -> nan

def link_length_spread_percent(pts_batch: torch.Tensor) -> torch.Tensor:
    """ (longest - shortest link) / mean link length per chain in percent -> [b, ] """

    link_lengths = (pts_batch - pts_batch.roll(1, dims=1)).norm(dim=2)
    return (link_lengths.amax(dim=1) - link_lengths.amin(dim=1)) / link_lengths.mean(dim=1) * 100

def radius_of_gyration(pts_batch: torch.Tensor) -> torch.Tensor:
    """ rms distance of the points from their center per chain -> [b, ] """

    centered = pts_batch - pts_batch.mean(dim=1, keepdim=True)
    return centered.pow(2).sum(dim=2).mean(dim=1).sqrt()
