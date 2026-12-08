from geometry_mnist.knotscramble.chain import ChainProps, construct_far_pairs_mask, construct_sobolev_kernel, estimate_packed_diameter, _max_realistic_bending_angle
from geometry_mnist.knotscramble.energy import EnergyWeights
from geometry_mnist.knotscramble.mix import MixParams, mixstep
from geometry_mnist.knotscramble.mix import NoiseFieldBatched
from dataclasses import dataclass

from geometry_mnist.knotscramble.sim import SimParams, simstep


import einops as eo
import numpy as np
import torch
from tqdm.auto import tqdm


@dataclass(frozen=True)
class ScrambleConfig:
    nsf_batch: NoiseFieldBatched
    sim_params: SimParams
    mix_params: MixParams
    e_weights: EnergyWeights
    chain_props: ChainProps
    n_steps_between_saves: int
    n_burnin_steps: int

    @classmethod
    def from_defaults(
        cls,
        n_pts: int,
        d0 :float,
        batch_size: int,
        avg_step_mixlen_per_d0: float,
        avg_decorrelation_mixlen_per_d0: float,
        dtype: torch.dtype,
        device: str,
    ) -> ScrambleConfig:

        avg_step_mixlen = avg_step_mixlen_per_d0 * d0 # keeps strand closing reasonably low (its just a heuristic tho!)
        n_steps_between_saves = max(1, round(avg_decorrelation_mixlen_per_d0 / avg_step_mixlen_per_d0))
        n_burnin_steps = 2 * n_steps_between_saves

        nsf_batch = NoiseFieldBatched(
            batch_size = batch_size,
            max_wavelength = 0.66 * estimate_packed_diameter(d0=d0, pack_ratio=0.80), # roughly at the scale of knot
            min_wavelength = 4.00 * (1/n_pts), # comfortably larger than chain-resolution!
            dtype = dtype,
        ).to(device)

        sim_params = SimParams(
            dt_limit = 1e-4, # auto limited mostly anyways 
        )

        mix_params = MixParams(
            dt = nsf_batch.get_recommended_dt("rk4"),
            v_avg_limit = avg_step_mixlen, # absolutely max 2-3 x diameter, otherwise strands can get veeery close
        )

        e_weights = EnergyWeights(
            conf = 1e-0,
            bend = 5e-2,
            crep = 1e-0,
            bend_a0 = 1.0 * _max_realistic_bending_angle(d0=d0, l0=1/n_pts),
            bend_margin = 0.8,
            crep_d0 = d0,
            crep_margin = 0.8,
        )

        K_1 = construct_sobolev_kernel(n_pts=n_pts, reach_percentage=0.5*d0, dtype=dtype)
        K_2 = torch.linalg.matrix_power(K_1, 2)
        chain_props = ChainProps(
            resolution = n_pts,
            far_pairs_mask = construct_far_pairs_mask(
                n_pts = n_pts,
                excl_percentage = 2.0 * d0 # allows tube to bend, at 0.5 x d0 (symmetric) almost no bending is possible
            ).to(device),
            sobolev_k1 = K_1.to(device),
            sobolev_k2 = K_2.to(device),
        )

        return cls(
            nsf_batch = nsf_batch,
            sim_params = sim_params,
            mix_params = mix_params,
            e_weights = e_weights,
            chain_props = chain_props,
            n_steps_between_saves = n_steps_between_saves,
            n_burnin_steps = n_burnin_steps
        )

def scramble_knot(
    pts: torch.Tensor,
    d0: float,
    batch_size: int,
    n_samples_to_generate: int,
    avg_step_mixlen_per_d0: float = 1.0, # heuristic
    avg_decorrelation_mixlen_per_d0: float = 12.0, # heuristic 
    dtype: torch.dtype = torch.float32,
) -> list[np.ndarray]:
    """ generates lots of random samples of a normalized and relaxed base knot (pts) """

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_pts = len(pts)

    pts_batch = eo.rearrange([pts]*batch_size, "b n d -> b n d") # list is the first dim in signature input
    pts_batch = pts_batch.to(dtype=dtype).to(device)

    cfg = ScrambleConfig.from_defaults(
        n_pts = n_pts,
        d0 = d0,
        batch_size = batch_size,
        avg_step_mixlen_per_d0 = avg_step_mixlen_per_d0,
        avg_decorrelation_mixlen_per_d0 = avg_decorrelation_mixlen_per_d0,
        dtype = dtype,
        device = device,
    )

    # RUN ----------------------------------------------------------------------
    t_mix = 0
    samples = []
    stepcount = 0

    pbar = tqdm(total=n_samples_to_generate, desc="samples", unit="smp", smoothing=0)
    while True:

        # --- mix
        pts_batch, delta_t_mix = mixstep(pts_batch, cfg.nsf_batch, cfg.mix_params, t0=t_mix)
        t_mix += delta_t_mix
        # --- sim
        pts_batch = simstep(pts_batch, cfg.chain_props, cfg.e_weights, cfg.sim_params)

        stepcount += 1

        # --- saving samples
        if stepcount < cfg.n_burnin_steps:
            continue

        if (stepcount % cfg.n_steps_between_saves) == 0:
            samples += list(pts_batch.clone().cpu().numpy())
            pbar.update(min(batch_size, n_samples_to_generate - pbar.n))

            if len(samples) >= n_samples_to_generate:
                break

    pbar.close()
    return samples[:n_samples_to_generate]