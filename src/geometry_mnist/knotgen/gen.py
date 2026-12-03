from geometry_mnist.knotgen.braidclosure import generate_braid_closure, resample_normalize_braid_closure
from geometry_mnist.knotgen.sim import relax_knot


import numpy as np


def generate_and_relax_knot(
    word: list[int],
    n_resample: int = 1024,
    n_steps: int = 800, # simulation steps
) -> np.ndarray:

    # braid closure base chain
    pts_raw       = generate_braid_closure(word, n_pts_per_ops=30)
    pts_resampled = resample_normalize_braid_closure(pts_raw, n_resample=n_resample)

    # relax knot
    pts_relaxed = relax_knot(pts_resampled, n_steps)

    return pts_relaxed
