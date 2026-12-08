import numpy as np
import torch
from pathlib import Path

from geometry_mnist.knotscramble.gen import scramble_knot
from geometry_mnist.paths import ROOT
from geometry_mnist.knotscramble.chain import arc_length_resample_batched
from geometry_mnist.knotscramble.chain import calc_total_ropelength_batched

from geometry_mnist.plotting.plots import plot_pts_scrub


def main(
    knot_path: Path = ROOT/ "data_generated" / "relaxed" / "relaxed_10_033.npy",
    n_resample: int = 1024,
    d0: float = 1/100,
    batch_size: int = 128,
    n_samples_to_generate: int = 2000,
) -> None:
    
    # TODO: turn this into just a input -> save some samples script
    
    # load one base knot (could also be done with multiple different ones) and create a batch  
    pts = torch.as_tensor(np.load(knot_path))
    
    # normalize knot
    pts = pts[None, :, :] # needs singleton batch dim for functions to work
    pts = arc_length_resample_batched(pts, n_resample=n_resample)
    pts -= pts.mean(dim=1, keepdim=True)
    pts /= calc_total_ropelength_batched(pts)[:, None, None]
    pts = pts.squeeze()
    
    # setup config
    samps = scramble_knot(
        pts,
        d0 = d0,
        batch_size = batch_size,
        n_samples_to_generate = n_samples_to_generate,
    )
    
    plot_pts_scrub(samps, max_frames=1024).show()

    
if __name__ == "__main__":    
    main()