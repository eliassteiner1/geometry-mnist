"""Dataset loading, train/test split, augmentation and the per-batch input pipeline.

Data facts (from notebooks/execute/02_scramble_knots.ipynb):
- one .npy per knot type, shape (5000, 1024, 3), closed chains, total length 1
- generated as 128 parallel trajectories, saved batch-wise: sample i belongs to trajectory i % 128.
  Consecutive saves of one trajectory are correlated, so we split train/test BY TRAJECTORY.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from geometry_mnist.paths import ROOT

DATA_PATH = ROOT / "data_generated" / "scrambled" / "run_01"
RELAXED_PATH = ROOT / "data_generated" / "relaxed"
LOG_DIR = Path(__file__).resolve().parents[1] / "results"  # learning_experiments/results

SAMPLES_PER_CLASS = 5000
N_TRAJECTORIES = 128  # parallel trajectories (= batch size) during generation
N_TEST_TRAJECTORIES = 26  # ~20% of the trajectories are held out


# ======================================================================================================================
# data
# ======================================================================================================================


def class_files() -> list[Path]:
    """one .npy file per knot type, sorted -> the class index is the position in this list"""
    return sorted(DATA_PATH.glob("*.npy"))


def class_names() -> list[str]:
    """knot names like '10_033', in class index order"""
    return [file.stem.removeprefix("scrambled_") for file in class_files()]


def load_dataset(n_pts: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """all classes -> points [N, n, 3] float32, labels [N], trajectory ids [N].

    n_pts: optional downsampling to every (1024 / n_pts)-th point.
    """
    points, labels, trajectory_ids = [], [], []
    for class_idx, file in enumerate(class_files()):
        chains = np.load(file)
        if n_pts is not None:
            chains = chains[:, :: chains.shape[1] // n_pts]
        points.append(chains)
        labels.append(np.full(len(chains), class_idx))
        trajectory_ids.append(np.arange(len(chains)) % N_TRAJECTORIES)
    return (
        torch.as_tensor(np.concatenate(points), dtype=torch.float32),
        torch.as_tensor(np.concatenate(labels), dtype=torch.long),
        torch.as_tensor(np.concatenate(trajectory_ids), dtype=torch.long),
    )


def trajectory_split(trajectory_ids: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (train_idx, test_idx). The same trajectory ids are held out for every class."""
    generator = torch.Generator().manual_seed(seed)
    test_trajectories = torch.randperm(N_TRAJECTORIES, generator=generator)[:N_TEST_TRAJECTORIES]
    is_test = torch.isin(trajectory_ids, test_trajectories)
    return (~is_test).nonzero().squeeze(1), is_test.nonzero().squeeze(1)


def save_index(sample_idx: torch.Tensor) -> torch.Tensor:
    """position of a sample within its trajectory (0 = first save after burn-in, up to 39)"""
    return (sample_idx % SAMPLES_PER_CLASS) // N_TRAJECTORIES


# ======================================================================================================================
# augmentation (all knot-type preserving)
# ======================================================================================================================


def random_rotation(batch_size: int, device, reflect: bool = False) -> torch.Tensor:
    """[b, 3, 3] uniformly random rotations; with reflect=True half of them are also mirrored.

    QR of a Gaussian matrix gives a random orthogonal Q. Multiplying by sign(diag(R)) makes the decomposition unique,
    which makes Q uniformly distributed. Flipping one column where det(Q) = -1 turns every Q into a proper rotation.
    """
    q, r = torch.linalg.qr(torch.randn(batch_size, 3, 3, device=device))
    q = q * torch.sign(torch.diagonal(r, dim1=1, dim2=2))[:, None, :]
    q[:, :, 0] *= torch.linalg.det(q)[:, None]
    if reflect:
        mirror_sign = torch.where(torch.rand(batch_size, device=device) < 0.5, -1.0, 1.0)
        q[:, :, 0] *= mirror_sign[:, None]
    return q


def cyclic_roll(x: torch.Tensor) -> torch.Tensor:
    """random start point per closed chain. x: [b, n, 3]"""
    b, n, _ = x.shape
    shift = torch.randint(0, n, (b, 1), device=x.device)
    rolled_idx = (torch.arange(n, device=x.device)[None] + shift) % n
    return torch.gather(x, 1, rolled_idx[:, :, None].expand(-1, -1, 3))


def random_reverse(x: torch.Tensor) -> torch.Tensor:
    """reverse the direction of travel along half of the chains"""
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    return torch.where(flip[:, None, None], x.flip(1), x)


def augment(x: torch.Tensor, rotate: bool = True, reflect: bool = False) -> torch.Tensor:
    """random start point, direction and (optionally) rotation / mirror image"""
    x = random_reverse(cyclic_roll(x))
    if rotate:
        x = x @ random_rotation(x.shape[0], x.device, reflect=reflect)
    return x


def random_permutation(x: torch.Tensor) -> torch.Tensor:
    """shuffle the points of every chain: destroys the chain order"""
    perm = torch.argsort(torch.rand(x.shape[:2], device=x.device), dim=1)
    return torch.gather(x, 1, perm[:, :, None].expand(-1, -1, 3))


# ======================================================================================================================
# input pipeline
# ======================================================================================================================


def make_prepare(features: Callable, n_pts: int, noise: float = 0.0, center: bool = True, shuffle: bool = False):
    """-> prepare(x_batch [b, 1024, 3], train) -> features(x), the dict of network inputs.

    1. subsample to n_pts points (every stride-th point, random offset when training)
    2. centre (optional: the first experiments ran without; the data is centred up to ~0.3% of the radius)
    3. training only: random start point, direction, rotation + mirror (all 10 knots are amphichiral), noise
    4. optional: random point order (unordered networks; also at test time)
    5. the feature set
    """

    @torch.no_grad()
    def prepare(x_batch: torch.Tensor, train: bool) -> dict:
        stride = x_batch.shape[1] // n_pts
        offset = torch.randint(0, stride, (1,)).item() if train else 0
        x_batch = x_batch[:, offset::stride]
        if center:
            x_batch = x_batch - x_batch.mean(1, keepdim=True)
        if train:
            x_batch = augment(x_batch, rotate=True, reflect=True)
            if noise > 0:
                x_batch = x_batch + noise * torch.randn_like(x_batch)
        if shuffle:
            x_batch = random_permutation(x_batch)
        return features(x_batch)

    return prepare
