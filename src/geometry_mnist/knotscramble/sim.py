from dataclasses import dataclass, fields
import math

import einops as eo
import numpy as np
import torch
from tqdm.auto import tqdm
from geometry_mnist.knotscramble.chain import ChainProps, _arc_length_resample_batched, _calc_total_ropelength_batched, _construct_far_pairs_mask, _construct_sobolev_kernel, _estimate_packed_diameter, _max_realistic_bending_angle
from geometry_mnist.knotscramble.energy import EnergyWeights, e_total_grad_batched
from geometry_mnist.knotscramble.noisefield import NoiseFieldBatched


@dataclass(frozen=True)
class SimParams:
    dt_limit: float
    max_strand_gap_closure: float = 0.25
    max_link_strain: float = 0.15
    sigma_security: float = 4.00 # for what counts as the empirical "max" of noise distribution
    sim_it_limit: int = 500 # just in case something is wrong with termination criteria

@dataclass(frozen=True)
class MixParams:
    dt: float
    v_avg_limit: float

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

@dataclass(frozen=True)
class ScrambleConfig:
    nsf_batch: NoiseFieldBatched
    sim_params: SimParams
    mix_params: MixParams
    e_weights: EnergyWeights
    chain_props: ChainProps
    n_steps_between_saves: int
    n_burnin_steps: int
    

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

def mixstep(
    pts_batch: torch.Tensor,
    nsf_batch: NoiseFieldBatched,
    mix_params: MixParams,
    t0: float = 0
) -> tuple[torch.Tensor, float]:
    """ mix until the summed up average v (step) has reached a limit """

    t = t0
    v_avg_total = 0

    while True:

        v_eff = nsf_batch.get_effective_velocity_rk4(pts_batch, t=t, dt=mix_params.dt)

        # update points and resample
        pts_batch += v_eff * mix_params.dt
        pts_batch = _arc_length_resample_batched(pts_batch)

        # step end
        t += mix_params.dt
        v_avg_total += v_eff.norm(dim=2).mean() * mix_params.dt
        if v_avg_total > mix_params.v_avg_limit:
            break

    # recenter and rescale
    pts_batch -= pts_batch.mean(dim=1, keepdim=True) # re-center each knot individually
    pts_batch /= _calc_total_ropelength_batched(pts_batch)[:, None, None]

    return pts_batch, t-t0

def simstep(
    pts_batch: torch.Tensor,
    chain_props: ChainProps,
    e_weights: EnergyWeights,
    sim_params: SimParams,
) -> torch.Tensor:

    needs_work = torch.ones(size=(pts_batch.shape[0], ), dtype=torch.bool, device=pts_batch.device)

    for _ in range(sim_params.sim_it_limit):

        # gather subbatch    
        idx = needs_work.nonzero().squeeze(dim=1) # active integer indices, only squeeze 1 otherwise batch dim gets exed
        pts_active = pts_batch[idx]

        # ===== calculating the total energy term and differentiating it to find the gradients (plus dist and angles)
        g, pts_batch_dst, pts_batch_cos_phi = e_total_grad_batched(pts_active, chain_props, e_weights)
        min_strandsep = pts_batch_dst[:, chain_props.far_pairs_mask].amin(dim=1).sqrt() # [b_active, ]
        min_link_cos_phi = pts_batch_cos_phi.amin(dim=1) # [b_active, ]
        
        # ===== preconditioning (smoothing) the gradients (n =^ m)
        g = torch.einsum("mn, bnd -> bmd", chain_props.sobolev_k2, g)

        # ===== dt checks (find the effective largest dt that this step can run with)
        dt_admissible = _max_admissible_dt_batched(g, min_strandsep, chain_props, sim_params)
        dt_eff = dt_admissible.binding

        # ===== actual update step - but with dt_eff
        dx = (-g/chain_props.linklen) * dt_eff[:, None, None]
        pts_active = pts_active + dx

        # ===== apply constraints
        pts_active -= pts_active.mean(dim=1, keepdim=True) # center
        pts_active /= _calc_total_ropelength_batched(pts_active)[:, None, None]
        pts_active = _arc_length_resample_batched(pts_active)

        # scatter subbatch
        pts_batch[idx] = pts_active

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


def _build_scramble_config(
    n_pts,
    d0,
    batch_size,
    avg_step_mixlen_per_d0,
    avg_decorrelation_mixlen_per_d0,
    dtype,
    device,
) -> ScrambleConfig:
    """ helper for reusable config generation """
    
    avg_step_mixlen = avg_step_mixlen_per_d0 * d0 # keeps strand closing reasonably low (its just a heuristic tho!)
    n_steps_between_saves = max(1, round(avg_decorrelation_mixlen_per_d0 / avg_step_mixlen_per_d0))
    n_burnin_steps = 2 * n_steps_between_saves



    # SETUP --------------------------------------------------------------------
    nsf_batch = NoiseFieldBatched(
        batch_size = batch_size,
        max_wavelength = 0.66 * _estimate_packed_diameter(d0=d0, pack_ratio=0.80), # roughly at the scale of knot
        min_wavelength = 4.00 * (1/n_pts), # comfortably larger than chain-resolution!
        dtype = dtype,
    ).to(device)

    sim_params = SimParams(
        dt_limit = 1e-3, # auto limited mostly anyways 
    )

    mix_params = MixParams(
        dt = nsf_batch.get_recommended_dt("rk4"),
        v_avg_limit = avg_step_mixlen, # absolutely max 2-3 x diameter, otherwise strands can get veeery close
    )

    e_weights = EnergyWeights(
        conf = 1e-0,
        bend = 1e-2,
        crep = 1e-0,
        bend_a0 = _max_realistic_bending_angle(d0=d0, l0=1/n_pts),
        bend_margin = 0.8,
        crep_d0 = d0,
        crep_margin = 0.8,
    )

    K_1 = _construct_sobolev_kernel(n_pts=n_pts, reach_percentage=0.5*d0, dtype=dtype)
    K_2 = torch.linalg.matrix_power(K_1, 2)
    chain_props = ChainProps(
        resolution = n_pts,
        far_pairs_mask = _construct_far_pairs_mask(
            n_pts = n_pts,
            excl_percentage = 2.0 * d0 # allows tube to bend, at 0.5 x d0 (symmetric) almost no bending is possible
        ).to(device),
        sobolev_k1 = K_1.to(device),
        sobolev_k2 = K_2.to(device),
    )




 

def scramble_knot(
    pts: torch.Tensor,
    d0: float,
    batch_size: int,
    n_samples_to_generate: int,
    avg_step_mixlen_per_d0: float = 0.5, # heuristic
    avg_decorrelation_mixlen_per_d0: float = 12, # heuristic 
    dtype: torch.dtype = torch.float32,
) -> list[np.ndarray]:
    """ generates lots of random samples of a normalized and relaxed base knot (pts) """

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_pts = len(pts)

    avg_step_mixlen = avg_step_mixlen_per_d0 * d0 # keeps strand closing reasonably low (its just a heuristic tho!)
    n_steps_between_saves = max(1, round(avg_decorrelation_mixlen_per_d0 / avg_step_mixlen_per_d0))
    n_burnin_steps = 2 * n_steps_between_saves

    pts_batch = eo.rearrange([pts]*batch_size, "b n d -> b n d") # list is the first dim in signature input
    pts_batch = pts_batch.to(dtype=dtype).to(device)

    # SETUP --------------------------------------------------------------------
    nsf_batch = NoiseFieldBatched(
        batch_size = batch_size,
        max_wavelength = 0.66 * _estimate_packed_diameter(d0=d0, pack_ratio=0.80), # roughly at the scale of knot
        min_wavelength = 4.00 * (1/n_pts), # comfortably larger than chain-resolution!
        dtype = dtype,
    ).to(device)

    sim_params = SimParams(
        dt_limit = 1e-3, # auto limited mostly anyways 
    )

    mix_params = MixParams(
        dt = nsf_batch.get_recommended_dt("rk4"),
        v_avg_limit = avg_step_mixlen, # absolutely max 2-3 x diameter, otherwise strands can get veeery close
    )

    e_weights = EnergyWeights(
        conf = 1e-0,
        bend = 1e-2,
        crep = 1e-0,
        bend_a0 = _max_realistic_bending_angle(d0=d0, l0=1/n_pts),
        bend_margin = 0.8,
        crep_d0 = d0,
        crep_margin = 0.8,
    )

    K_1 = _construct_sobolev_kernel(n_pts=n_pts, reach_percentage=0.5*d0, dtype=dtype)
    K_2 = torch.linalg.matrix_power(K_1, 2)
    chain_props = ChainProps(
        resolution = n_pts,
        far_pairs_mask = _construct_far_pairs_mask(
            n_pts = n_pts,
            excl_percentage = 2.0 * d0 # allows tube to bend, at 0.5 x d0 (symmetric) almost no bending is possible
        ).to(device),
        sobolev_k1 = K_1.to(device),
        sobolev_k2 = K_2.to(device),
    )

    # RUN ----------------------------------------------------------------------
    t_mix = 0
    samples = []
    stepcount = 0

    pbar = tqdm(total=n_samples_to_generate, desc="samples", unit="smp", smoothing=1)
    while True:

        # --- mix
        pts_batch, delta_t_mix = mixstep(pts_batch, nsf_batch, mix_params, t0=t_mix)
        t_mix += delta_t_mix
        # --- sim
        pts_batch = simstep(pts_batch, chain_props, e_weights, sim_params)

        stepcount += 1

        # --- saving samples
        if stepcount < n_burnin_steps:
            continue

        if (stepcount % n_steps_between_saves) == 0:
            samples += list(pts_batch.clone().cpu().numpy())
            pbar.update(min(batch_size, n_samples_to_generate - pbar.n))

            if len(samples) >= n_samples_to_generate:
                break

    return samples[:n_samples_to_generate]