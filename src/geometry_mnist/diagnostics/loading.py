""" loading base knots for tests and showcases """

from pathlib import Path

import numpy as np
import torch

from geometry_mnist.knotscramble.chain import arc_length_resample_batched, calc_total_ropelength_batched


def load_normalized_knot(path: str | Path, n_pts: int) -> torch.Tensor:
    """ loads a relaxed knot, resamples it to n_pts, centers it and scales it to unit ropelength -> [n, 3] """

    pts_batch = torch.as_tensor(np.load(path))[None, :, :] # the chain helpers expect a batch dim
    pts_batch = arc_length_resample_batched(pts_batch, n_resample=n_pts)
    pts_batch = pts_batch - pts_batch.mean(dim=1, keepdim=True)
    pts_batch = pts_batch / calc_total_ropelength_batched(pts_batch)[:, None, None]
    return pts_batch[0]

def identical_start_batch(
    path: str | Path, n_pts: int, batch_size: int, device: str, dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """ loads a knot and copies it into every batch slot, so all chains start from the same state -> [b, n, 3] """

    pts = load_normalized_knot(path, n_pts).to(device, dtype)
    return pts.expand(batch_size, -1, -1).clone() # expand only creates a view on one chain, clone gives every chain its own memory
