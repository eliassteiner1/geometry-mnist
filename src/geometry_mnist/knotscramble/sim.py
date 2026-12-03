from dataclasses import dataclass, fields
import math
from typing import Callable

import torch
from geometry_mnist.knotscramble.chain import ChainProps, arc_length_resample_batched, calc_total_ropelength_batched
from geometry_mnist.knotscramble.events import StepEvent
from geometry_mnist.knotscramble.energy import EnergyWeights, e_total_grad_batched


@dataclass(frozen=True)
class SimParams:
    dt_limit: float
    max_strand_gap_closure: float = 0.30
    max_link_strain: float = 0.20
    sigma_security: float = 4.00 # for what counts as the empirical "max" of noise distribution
    sim_it_limit: int = 500 # just in case something is wrong with termination criteria

@dataclass(frozen=True)
class DtAdmissible:
    limiter: float
    pushabs: torch.Tensor # [b, ]
    pushdff: torch.Tensor # [b, ]

    def _stacked(self) -> torch.Tensor:
        return torch.stack([
            torch.full_like(self.pushabs, fill_value=self.limiter), # expand, this scalar applies everywhere
            self.pushabs,
            self.pushdff,
        ])  # [3, b]

    @property
    def binding(self) -> torch.Tensor:
        return self._stacked().amin(dim=0)  # [b, ]

    @property
    def binding_reason(self) -> list[str]:
        names = [f.name for f in fields(self)]
        idx = self._stacked().argmin(dim=0)  # [b], 0 / 1 / 2
        return [names[i] for i in idx.tolist()]

def _max_admissible_dt_batched(
    g: torch.Tensor, min_strandsep: torch.Tensor,
    chain_props: ChainProps,
    sim_params: SimParams,
) -> DtAdmissible:
    """ finds the maxium timestep that is possible with the current chain layout - so that no limits are violated: no strands can come too close to each other (max_strand_gap_closure * min_present_strand_sep) and no links should be stretched too much (max_link_strain * linklen) """

    disp_limit_strandsep = sim_params.max_strand_gap_closure * min_strandsep # [b, ]
    disp_limit_links = sim_params.max_link_strain * chain_props.linklen # scalar

    push_per_dt = -g/chain_props.linklen # [b, n, d]
    max_push_per_dt = push_per_dt.norm(dim=2).amax(dim=1) # [b, ]
    max_pushdiff_per_dt = (push_per_dt - push_per_dt.roll(shifts=1, dims=1)).norm(dim=2).amax(dim=1) # [b, ]

    dt_limit_push = disp_limit_strandsep / max_push_per_dt
    dt_limit_pushdiff = disp_limit_links / max_pushdiff_per_dt

    dt_admissible = DtAdmissible(
        limiter = sim_params.dt_limit,
        pushabs = dt_limit_push,
        pushdff = dt_limit_pushdiff,
    )

    return dt_admissible

def simstep(
    pts_batch: torch.Tensor,
    chain_props: ChainProps,
    e_weights: EnergyWeights,
    sim_params: SimParams,
    callback: Callable[[StepEvent], None] | None = None, # (for diagnostics)
) -> torch.Tensor:
    """ relax until all chains satisfy the strand separation and bending criteria (or iteration limit is reached) """

    needs_work = torch.ones(size=(pts_batch.shape[0], ), dtype=torch.bool, device=pts_batch.device)
    pts_batch = pts_batch.clone() # scatter below writes in place, so work on fresh copy

    for it in range(sim_params.sim_it_limit):

        # gather subbatch    
        idx = needs_work.nonzero().squeeze(dim=1) # active integer indices, only squeeze 1 otherwise batch dim gets exed
        pts_active = pts_batch[idx]

        # ===== calculating the total energy term and differentiating it to find the gradients (plus dist and angles)
        g, pts_active_dst, pts_active_cos_phi = e_total_grad_batched(pts_active, chain_props, e_weights)
        min_strandsep = pts_active_dst[:, chain_props.far_pairs_mask].amin(dim=1).sqrt() # [b_active, ]
        min_link_cos_phi = pts_active_cos_phi.amin(dim=1) # [b_active, ]
        
        # ===== preconditioning (smoothing) the gradients (n =^ m)
        g = torch.einsum("mn, bnd -> bmd", chain_props.sobolev_k2, g)

        # ===== dt checks (find the effective largest dt that this step can run with)
        dt_admissible = _max_admissible_dt_batched(g, min_strandsep, chain_props, sim_params)
        dt_eff = dt_admissible.binding
        
        # ===== actual update step - but with dt_eff
        dx = (-g/chain_props.linklen) * dt_eff[:, None, None]
        pts_next = pts_active + dx

        # ===== apply constraints
        pts_next_constr = pts_next - pts_next.mean(dim=1, keepdim=True) # center
        pts_next_constr = pts_next_constr / calc_total_ropelength_batched(pts_next_constr)[:, None, None]
        
        if callback is not None: # (just diagnostics)
            callback(
                StepEvent("sim:update", it, idx, pts_active, pts_next_constr, min_strandsep, min_link_cos_phi, dt_eff)
            )
        
        pts_next_resampled = arc_length_resample_batched(pts_next_constr)
        
        if callback is not None: # (just diagnostics)
            callback(
                StepEvent("sim:resample", it, idx, pts_next_constr, pts_next_resampled)
            )
        
        # scatter subbatch
        pts_batch[idx] = pts_next_resampled
        
        # update selector (find out which part of batch has reached termination criterion). this could already be done after calculating g and pts_dists, but once the gradients are calculated, one might as well do another sim step, as it generally doesn't push strands together (only minimally).
        still_needs_work = (
            (min_strandsep <= (e_weights.crep_margin * e_weights.crep_d0)) |
            (min_link_cos_phi <= math.cos(e_weights.bend_a0 / e_weights.bend_margin))
        )
        needs_work[idx] = still_needs_work

        if not torch.any(needs_work):
            break
    else:
        print(f"warning: sim iteration limit reached!")

    return pts_batch

