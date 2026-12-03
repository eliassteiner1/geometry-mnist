import math
import torch
from dataclasses import dataclass

from geometry_mnist.knotgen.chain import ChainProps

@dataclass(frozen=True)
class EnergyWeights: 
    conf: float
    bend: float
    bend_a0: float
    bend_margin: float # slightly extends potential and lowers termination threshold -> more robust
    crep: float
    crep_d0: float
    crep_margin: float # slightly extends potential and lowers termination threshold -> more robust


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
    
    
def _e_confinement_batched(pts_batch: torch.Tensor) -> torch.Tensor:
    """ the further away from the origin all points are the more energy. use square of distances to not have a linear energy and no kink at origin. basically a bowl shaped potential """
    
    distances_from_origin_squared = (pts_batch**2).sum(dim=2) # [b, n]
    e = distances_from_origin_squared.sum(dim=1) # [b, ]
    return e

def _e_bending_batched(cos_phi: torch.Tensor, a0: float, potential_offset: float) -> torch.Tensor:
    """ forces two consecutive segments to be colinear. going via the angle is unnecessary as an arccos corrupts the gradients. instead 1 - cos(phi) is used as the "bending energy". this is also square weighted as for small angles. the 1 - cos(phi) is ~= phi^2 / 2. A cutoff angle a0 give this energy a dead-band in the middle, to make it behave mor like a real rope / tube. only at a certain bending angle will the bendin stiffness begin to increase sharply"""
    
    a0 = potential_offset * a0 # helps dampen the potential a bit (gives it slightly more reach)

    e = ((math.cos(a0) - cos_phi).clamp(min=0)**2).sum(dim=1) # [b, ]
    return e
    
def _e_repulse_close_batched(
    pts_batch_dst: torch.Tensor, far_pairs_mask: torch.Tensor, 
    d0: float, potential_offset: float
) -> torch.Tensor:
    """ zero for d >= d0, smooth at d0, grows like (d0/d)^4 below it. d0 = tube diameter, where d = distances """
    
    d0 = potential_offset * d0 # helps dampen motion of two strands approaching each other; potential starts a bit early
    
    dist_normed = pts_batch_dst.clip(min=1e-12) / d0**2 # (d/d0)², dimensionless [b, n, n]
    potential = (1/dist_normed - 1).clamp(min=0)**2 # (d0²/d² − 1)², zero beyond d0
    e = (far_pairs_mask[None, :, :] * potential).sum(dim=(1, 2)) # [b, ]
    return e
    
def e_total_batched(
    pts_batch: torch.Tensor, pts_batch_dst: torch.Tensor, cos_phi: torch.Tensor, 
    chain_props: ChainProps,
    e_weights: EnergyWeights,
) -> torch.Tensor:
    """ individual contributions have be normalized to a circle of unit circumference """

    l0 = chain_props.linklen
    
    e = 0
    e += e_weights.conf * (l0/2) * _e_confinement_batched(pts_batch)
    e += e_weights.bend * _e_bending_batched(cos_phi, e_weights.bend_a0, 1*e_weights.bend_margin) 
    e += e_weights.crep * (l0**2) * _e_repulse_close_batched(
        pts_batch_dst, chain_props.far_pairs_mask, e_weights.crep_d0, 1/e_weights.crep_margin
    )
    
    return e



def e_total_grad_batched(
    pts_batch: torch.Tensor,
    chain_props: ChainProps,
    e_weights: EnergyWeights,   
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  
    
    # autograd operations and distance matrix & cos phi angles can be reused later
    pts_batch_autograd = pts_batch.detach().requires_grad_(True) # only this local copy is ever tracked
    pts_batch_dst_autograd = _calc_distances_squared_batched(pts_batch_autograd)
    pts_batch_cos_phi_autograd = _calc_cos_phi_batched(pts_batch_autograd)
    
    e = e_total_batched(
        pts_batch_autograd, pts_batch_dst_autograd, pts_batch_cos_phi_autograd,
        chain_props,
        e_weights,
    )

    (g, ) = torch.autograd.grad(e.sum(), pts_batch_autograd)
    
    return g, pts_batch_dst_autograd.detach(), pts_batch_cos_phi_autograd.detach()
    



