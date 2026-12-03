import math
import einops as eo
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



def _construct_far_pairs_mask(n_pts: int, excl_percentage: float = 0.02) -> torch.Tensor:
    """ mask to exclude the points that are close on the arc (thick diagonal matrix); works for uniform link length. determine what's close as a percentage of the total ropelength (excl_percentage) """

    idx = torch.arange(n_pts)
    arc_distances = (idx[:, None] - idx[None, :]).abs()
    arc_distances = torch.minimum(arc_distances, n_pts - arc_distances) # assumes a looped chain, can go either way
    mask = arc_distances > excl_percentage*n_pts
    return mask

def _construct_sobolev_kernel(n_pts: int, reach_percentage: float = 0.02) -> torch.Tensor:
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
    A_INV = torch.linalg.inv(A)

    return (A_INV).to(torch.float64)

def _calc_distances_squared(pts: torch.Tensor) -> torch.Tensor:
    """ square matrix of the distances between all point pairs """

     # transpose one copy of the points, broadcasting automatically happens for the difference
    dst = ((eo.rearrange(pts, "n dim -> n 1 dim") - eo.rearrange(pts, "n dim -> 1 n dim"))**2).sum(dim=2)
    return dst

def _calc_total_ropelength(pts: torch.Tensor) -> torch.Tensor:
    """ find the total ropelength of a chain (assumed to be circulant) """
    
    dists  = (pts - pts.roll(shifts=1, dims=0)).norm(dim=1)
    length = dists.sum()
    return length

def _arc_length_resample(pts: torch.Tensor) -> torch.Tensor:
    """ PBD: resamples the points by uniform arc length, ropelength is approximately preserved """

    # TODO: why does this totally change the behaviour of the crumpling? now strands slide and meander
    n_pts = len(pts)

    # stuff from the input chain
    vecs_in = torch.roll(pts, shifts=-1, dims=0) - pts
    linklens_in = torch.linalg.norm(vecs_in, dim=1)
    total_ropelength = linklens_in.sum()
    arclens_in = torch.roll(torch.cumsum(linklens_in, dim=0), shifts=1) # point 0 should be at arc_length 0
    arclens_in[0] = 0

    # arc-length of each new regularly distributed point
    arclens_new = torch.arange(n_pts, device=pts.device, dtype=pts.dtype) * (total_ropelength / n_pts)

    # find which "old segment" (vector) each new point is on 
    # right=True skips zero-length segments
    pivot_idx = torch.clamp(torch.searchsorted(arclens_in, arclens_new, right=True) - 1, min=0)

    # now interpolate new points on their segment
    frac_along_vec = (arclens_new - arclens_in[pivot_idx]) / linklens_in[pivot_idx]
    new_pts = pts[pivot_idx, :] + frac_along_vec[:, None] * vecs_in[pivot_idx]

    return new_pts