import numpy as np
import torch

from geometry_mnist.knotscramble.sim import scramble_knot
from geometry_mnist.paths import ROOT
from geometry_mnist.knotscramble.chain import _arc_length_resample_batched
from geometry_mnist.knotscramble.chain import _calc_total_ropelength_batched

from geometry_mnist.plotly.plots import plot_pts_scrub


def main():
    
    n_resample = 1024
    
    # load one base knot (could also be done with multiple different ones) and create a batch  
    knot_path = ROOT/"results/relaxed/10_088.npy"
    pts = torch.as_tensor(np.load(knot_path))
    
    # normalize knot
    pts = pts[None, :, :] # needs singleton batch dim for functions to work
    pts = _arc_length_resample_batched(pts, n_resample=n_resample)
    pts -= pts.mean(dim=1, keepdim=True)
    pts /= _calc_total_ropelength_batched(pts)[:, None, None]
    pts = pts.squeeze()
    
    # setup config
    s = scramble_knot(
        pts,
        d0 = 1/100,
        batch_size = 1,
        n_samples_to_generate = 100,
        
        avg_decorrelation_mixlen_per_d0=0.5
    )
    
    plot_pts_scrub(s, max_frames=256).show()

    
if __name__ == "__main__":    
    main()