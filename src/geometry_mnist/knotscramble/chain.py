import math
from functools import lru_cache

import torch


from dataclasses import dataclass


@dataclass(frozen=True)
class ChainProps:

    resolution: int
    far_pairs_mask: torch.Tensor
    sobolev_k1: torch.Tensor
    sobolev_k2: torch.Tensor

    @property
    def linklen(self) -> float:
        # a knot chain is ideally always assumed to be normalized to ropelength=1
        return 1/self.resolution

    @property
    def sobolev_k1_gain_point(self) -> float:
        # gain from smoothing with this kernel -> changes standard deviation of noise that is smoothed
        return float(self.sobolev_k1[0, :].norm())

    @property
    def sobolev_k1_gain_diff(self) -> float:
        # gain from smoothing with this kernel -> changes standard deviation of difference between two adjacent random sample from noise that is smoothed
        return float((self.sobolev_k1[0, :] - self.sobolev_k1[0, :].roll(shifts=1)).norm())


def arc_length_resample_batched(pts_batch: torch.Tensor, n_resample: int = 0) -> torch.Tensor:
    """ PBD: resamples the points by uniform arc length, ropelength is approximately preserved. n resample can either change the number of point or if set to 0 it uses the input number of points. """

    # in -> pts_batch: [batch, npoints, dim]

    if n_resample == 0:
        n_pts = pts_batch.shape[1]
    elif n_resample > 0:
        n_pts = n_resample
    else:
        raise ValueError(f"n_resample must be >= 0! (got {n_resample})")
    
    # stuff from the input chain
    vecs_in = torch.roll(pts_batch, shifts=-1, dims=1) - pts_batch # [b, n, d]
    linklens_in = torch.linalg.norm(vecs_in, dim=2) # [b, n]
    total_ropelength = linklens_in.sum(dim=1) # [b, ]

    arclens_in = torch.cumsum(linklens_in, dim=1) # [b, n]
    arclens_in = torch.roll(arclens_in, shifts=1, dims=1) # point point 1 should have arclength link_0 etc...
    arclens_in[:, 0] = 0 # [b, n]

    # arc-length value of each new, regularly distributed point. slightly offset the starting point to not get a kink at index 0...
    l0 = (total_ropelength / n_pts) # [b, ]
    offset = (torch.rand_like(l0) - 0.5) * l0 # [b, ], symmetric -> no net drift
    arclens_new = offset[:, None] + l0[:, None] * torch.arange(
        n_pts,
        device=pts_batch.device,
        dtype=pts_batch.dtype
    )[None, :]
    arclens_new = arclens_new % total_ropelength[:, None] # [b, n], wraps negative onto the closing segment

    # find which "old segment" (vector) each new point is on, searches last dim
    # right=True skips zero-length segments
    pivot_idx = torch.searchsorted(arclens_in, arclens_new, right=True) - 1
    pivot_idx = torch.clamp(pivot_idx, min=0, max=None) # [b, n]

    # now interpolate new points on their segment (gather is the same as arr[arange(b), pivot_idx] "fancy indexing")
    batch_idx = torch.arange(pts_batch.shape[0], device=pts_batch.device)[:, None] # [b, 1]
    arclens_pivot = arclens_in[batch_idx, pivot_idx]
    linklens_pivot = linklens_in[batch_idx, pivot_idx]
    frac_new_pt_along_old_segment = (arclens_new - arclens_pivot) / linklens_pivot # [b, n]
    new_pts = (
        pts_batch[batch_idx, pivot_idx, :]
        + frac_new_pt_along_old_segment[:, :, None] * vecs_in[batch_idx, pivot_idx, :]
    ) # [b, n, d]

    return new_pts


def calc_total_ropelength_batched(pts_batch: torch.Tensor) -> torch.Tensor:
    """ find the total ropelength of a chain (assumed to be circulant). returns length for each chain of the batch """

    dists = (pts_batch - pts_batch.roll(shifts=1, dims=1)).norm(dim=2) # [b, n]
    length = dists.sum(dim=1) # [b, ]

    return length


def construct_far_pairs_mask(n_pts: int, excl_percentage: float = 0.02) -> torch.Tensor:
    """ mask to exclude the points that are close on the arc (thick diagonal matrix); works for uniform link length. determine what's close as a percentage of the total ropelength (excl_percentage) """

    idx = torch.arange(n_pts)
    arc_distances = (idx[:, None] - idx[None, :]).abs()
    arc_distances = torch.minimum(arc_distances, n_pts - arc_distances) # assumes a looped chain, can go either way
    mask = arc_distances > excl_percentage*n_pts
    return mask.to(torch.bool)


def construct_sobolev_kernel(
    n_pts: int, reach_percentage: float = 0.02,
    dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """ generates the smoothing kernel matrix from sobolev gradients (this is H1 metric). the reach percentage is the "strength" of the smoothing; as a percentage of the entire chain length, it says at what point the kernel decays to less than 1/e (37%) strength (only valid ~0.2, then the wraparound effects of a closed chain start to become important). Note: the reach on the H2 squared version for gradients is ~2 times! """

    # define alpha in terms of the entire chain length (more or less cutoff @37% strength of kernel)
    ell = reach_percentage * n_pts
    if ell == 0:
        alpha = 0
    else:
        alpha = 1.0 / (4 * math.sinh(1 / (2*ell))**2)

    # Sobolev kernel (screened Poisson / Laplacian smoothing), periodic chain:
    #
    #   L = periodic 1D Laplacian:  (L u)_i = u_{i+1} - 2 u_i + u_{i-1}
    #   A = I - alpha * L
    #   K = A^{-1}                  ->  K_ij ~ exp(-|i-j| / ell)   (two-sided exponential smoothing)
    #
    #   alpha chosen so the decay length is exactly ell points:
    #       1/alpha = 2 cosh(1/ell) - 2 = 4 sinh^2(1 / (2 ell))      (alpha ~ ell^2 for large ell)
    #   ell = reach_percentage * n_points    -> K drops to 1/e (~37%) at distance ell
    #
    #   usage:  push uses K @ K   (H^2, matches bending; reach ~ 2.15 ell)
    #           noise uses K      (since K K^T = K^2  ->  correct temperature)
    I = torch.eye(n_pts, dtype=torch.float64)
    L = -2*I  + I.roll(shifts=1, dims=0) + I.roll(shifts=-1, dims=0)
    A = I - alpha*L
    A_INV = torch.linalg.inv(A) # [n, n]

    return A_INV.to(dtype)


def estimate_packed_diameter(d0: float, pack_ratio: float = 0.80, l_total: float = 1.0) -> float:
    """ diameter of a ball that holds a tube (diameter d0, given length) at volume fraction = pack_ratio """

    return 2 * ((3 * (d0/2)**2 * l_total / (4 * pack_ratio)) ** (1 / 3))

def _max_realistic_bending_angle(d0: float, l0: float) -> float:
    """ maxium realistic bending angle per segment of a "realistic" tube (cant self intersect) with diameter d0 """
    
    return 2 * math.asin(l0/d0)


def _calc_distances_squared_batched(pts_batch: torch.Tensor) -> torch.Tensor:
    """ square matrix of squared distances between all point pairs [b, n, n], computed with the expansion |xi - xj|² = |xi|² + |xj|² - 2 xi·xj so no [b, n, n, d] difference tensor is ever built. fp32 cancellation makes tiny distances slightly inaccurate (and can make them slightly negative, hence the clamp), which is negligible at the knot's scale relative to d0². """

    sq = (pts_batch * pts_batch).sum(dim=2) # [b, n]
    dstsq = sq[:, :, None] + sq[:, None, :] - 2*torch.einsum("bnd, bmd -> bnm", pts_batch, pts_batch) # [b, n, n]
    dstsq = dstsq.clamp(min=0)
    return dstsq


def _calc_cos_phi_batched (pts_batch: torch.Tensor) -> torch.Tensor:
    """ precompute the cos of the angles between successive links """

    # both v: [b, n, d]
    v_prev = pts_batch - pts_batch.roll(shifts=1, dims=1)  # x_i − x_{i−1}: edge from i−1 to i
    v_next = pts_batch.roll(shifts=-1, dims=1) - pts_batch # x_{i+1} − x_i: edge from i to i+1
    cos_phi = torch.einsum("bnd, bnd -> bn", v_prev, v_next) / (v_prev.norm(dim=2) * v_next.norm(dim=2)) # [b, n]
    return cos_phi