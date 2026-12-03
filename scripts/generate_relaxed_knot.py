import tyro
import torch
import numpy as np
from pathlib import Path

from geometry_mnist.knotgen.braidclosure import generate_braid_closure
from geometry_mnist.knotgen.braidclosure import resample_normalize_braid_closure
from geometry_mnist.knotgen.chain import ChainProps, construct_far_pairs_mask, construct_sobolev_kernel
from geometry_mnist.knotgen.energy import EnergyWeights
from geometry_mnist.knotgen.sim import SimParams, simstep



def _relax_knot(pts: np.ndarray, n_steps: int, e_weights: EnergyWeights, sim_params: SimParams) -> np.ndarray:
    #TODO: move to src too maybe
    
    # setup
    pts = torch.as_tensor(pts, dtype=torch.float64)
    K_1 = construct_sobolev_kernel(n_pts=len(pts), reach_percentage=0.02) # not super critical here as no small kinks
    K_2 = torch.linalg.matrix_power(K_1, 2)

    chain_props = ChainProps(
        resolution=len(pts),
        far_pairs_mask=construct_far_pairs_mask(n_pts=len(pts), excl_percentage=0.02), # not critical as no bends
        sobolev_k1=K_1,
        sobolev_k2=K_2,
    )

    # RUN 
    for i in range(n_steps):
        
        result = simstep(pts, chain_props, e_weights, sim_params)
        pts = result.pts_next
        
        # logging 
        limiter_ratio = result.dt_info.limiter / min(v for k, v in vars(result.dt_info).items() if k != "limiter")
        print(
            f"step: {i+1:05d}  |  " 
            f"e = {result.e:010.3e}  |  "
            f"dt_eff = {result.dt_info.binding:010.3e},  "
            f"dt_reason: {result.dt_info.binding_reason},  " 
            f"limiter_ratio: {limiter_ratio:.4f}"
        )

    return pts.numpy()



def main(
    word: list[int],
    save_path: Path,
    n_resample: int = 1024,
    n_steps: int = 800,
    e_weights: EnergyWeights = EnergyWeights(
        conf=1,
        bend=1,
        frep=20,
        crep=10,
        crep_r0=1/80,
    ),
    sim_params: SimParams = SimParams(
        dt_limit=1e-4,
        temperature=0.00,
    )
) -> None:
    
    # braid closure base chain
    pts_raw       = generate_braid_closure(word, n_pts_per_ops=30)
    pts_resampled = resample_normalize_braid_closure(pts_raw, n_resample=n_resample)

    # relax knot
    pts_relaxed = _relax_knot(pts_resampled, n_steps, e_weights=e_weights, sim_params=sim_params)

    # save the knot
    np.save(save_path, pts_relaxed)
    print("saved relaxed knot!")

    return


if __name__ == "__main__":
    tyro.cli(main)





