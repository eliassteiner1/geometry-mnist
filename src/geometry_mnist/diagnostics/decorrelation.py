""" shape similarity between two states, to measure how fast mixing decorrelates samples

two states are compared by a "fingerprint": the distances between a subset of points.
distances don't change under rotation and translation, so no alignment is needed.
"""

import torch


def _far_pairs_upper_triangle(n_sampled: int, min_arc_frac: float, device: torch.device) -> torch.Tensor:
    """ mask [m, m] of sampled point pairs (i < j) that are at least min_arc_frac of the closed chain apart """

    sample_idx = torch.arange(n_sampled, device=device)
    index_dist = (sample_idx[:, None] - sample_idx[None, :]).abs()
    arc_dist = torch.minimum(index_dist, n_sampled - index_dist)
    min_arc_dist = max(1, int(min_arc_frac * n_sampled))
    return torch.triu(arc_dist >= min_arc_dist, diagonal=1) # upper triangle: every pair only once

def _distance_fingerprint(pts_batch: torch.Tensor, point_idx: torch.Tensor, pairs_mask: torch.Tensor) -> torch.Tensor:
    """ distances between the selected points, standardized to zero mean and unit norm per chain -> [b, n_pairs] """

    sampled = pts_batch[:, point_idx].double()
    distances = torch.cdist(sampled, sampled)[:, pairs_mask]
    distances = distances - distances.mean(dim=1, keepdim=True)
    return distances / distances.norm(dim=1, keepdim=True) # dot product of two such vectors = pearson correlation

def shape_correlation(
    pts_batch_a: torch.Tensor, pts_batch_b: torch.Tensor,
    stride: int = 8, min_arc_frac: float = 0.1, max_shift: int = 64, shift_step: int = 2,
) -> torch.Tensor:
    """ pearson correlation of the distance fingerprints of chain pairs from two batches [b, n, 3] -> [b, ] """

    n_pts = pts_batch_a.shape[1]
    n_sampled = n_pts // stride # every stride-th point is plenty to capture the shape, and much cheaper
    sample_idx = torch.arange(n_sampled, device=pts_batch_a.device) * stride

    # close pairs are always at ~their arc distance, in every shape -> they would only add fake correlation
    pairs_mask = _far_pairs_upper_triangle(n_sampled, min_arc_frac, pts_batch_a.device)
    fingerprint_a = _distance_fingerprint(pts_batch_a, sample_idx, pairs_mask)

    # the resampler slowly drifts which physical point has index 0, so point k in a isn't exactly point k in b.
    # compare against cyclically shifted indices of b and keep the best match
    correlations = []
    for shift in range(-max_shift, max_shift + 1, shift_step):
        fingerprint_b = _distance_fingerprint(pts_batch_b, (sample_idx + shift) % n_pts, pairs_mask)
        correlations.append((fingerprint_a * fingerprint_b).sum(dim=1))
    return torch.stack(correlations).amax(dim=0)
