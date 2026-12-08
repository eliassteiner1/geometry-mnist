"""Stage 99: common baselines from the literature. Here: drop the chain order (unordered points).

stage99_ver01 PointNet2 (feature set pointcloud, shuffle=True): PointNet++ (SSG classification variant,
Qi et al. 2017) on UNORDERED raw xyz. No chain order, no hand-made features. Architecture and
hyperparameters follow the standard ModelNet40 SSG config, scaled to 512 input points:
    SA(256 centers, r=0.2, k=32, [64, 64, 128])
    SA(64 centers,  r=0.4, k=64, [128, 128, 256])
    SA(global, [256, 512, 1024])  -> FC 512 -> 256 -> 10 (dropout 0.4)
Coordinates are divided by 0.05 (~ knot radius), so the radii mean the same as on unit-sphere ModelNet shapes.
In raw units r=0.2 -> 0.01 = one tube diameter, r=0.4 -> 0.02.
"""

import torch
import torch.nn as nn


def farthest_point_sample(xyz: torch.Tensor, n_samples: int) -> torch.Tensor:
    """xyz [b, n, 3] -> indices [b, n_samples] of well-spread points: each next point is the one farthest from all
    points chosen so far. Starts at point 0 (the points are randomly permuted anyway)."""
    b, n, _ = xyz.shape
    chosen = torch.zeros(b, n_samples, dtype=torch.long, device=xyz.device)
    dist_to_chosen = torch.full((b, n), float("inf"), device=xyz.device)
    farthest = torch.zeros(b, dtype=torch.long, device=xyz.device)
    batch_idx = torch.arange(b, device=xyz.device)
    for i in range(n_samples):
        chosen[:, i] = farthest
        dist_to_new = (xyz - xyz[batch_idx, farthest][:, None]).pow(2).sum(-1)
        dist_to_chosen = torch.minimum(dist_to_chosen, dist_to_new)
        farthest = dist_to_chosen.argmax(-1)
    return chosen


def ball_query(xyz: torch.Tensor, centers: torch.Tensor, radius: float, k: int) -> torch.Tensor:
    """-> [b, m, k] indices of up to k points within the radius of each centre (nearest first).
    Missing slots are filled with the nearest point."""
    dist = torch.cdist(centers, xyz)
    dist = torch.where(dist <= radius, dist, torch.full_like(dist, float("inf")))
    nearest_dist, nearest_idx = dist.topk(min(k, xyz.shape[1]), dim=-1, largest=False)
    return torch.where(torch.isinf(nearest_dist), nearest_idx[:, :, :1], nearest_idx)


def gather(values: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """values [b, n, c] at the indices idx [b, ...] -> [b, ..., c]"""
    b = values.shape[0]
    flat_idx = idx.reshape(b, -1)
    out = torch.gather(values, 1, flat_idx[..., None].expand(-1, -1, values.shape[-1]))
    return out.view(*idx.shape, values.shape[-1])


def shared_mlp(c_in: int, channels: list[int]) -> nn.Sequential:
    """the same MLP on every point of every group (1x1 convs on [b, c, groups, points])"""
    layers = []
    for c in channels:
        layers += [nn.Conv2d(c_in, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
        c_in = c
    return nn.Sequential(*layers)


class SetAbstraction(nn.Module):
    """sample centres (FPS), group their neighbours (ball query), MLP on relative coordinates + features, max-pool.

    n_centers=None: one global group with all points, coordinates relative to the origin.
    """

    def __init__(self, n_centers: int | None, radius: float, k: int, c_in: int, channels: list[int]) -> None:
        super().__init__()
        self.n_centers, self.radius, self.k = n_centers, radius, k
        self.mlp = shared_mlp(c_in + 3, channels)

    def forward(self, xyz: torch.Tensor, features: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.n_centers is None:
            grouped = xyz[:, None] if features is None else torch.cat([xyz, features], -1)[:, None]  # [b, 1, n, c]
            centers = xyz.new_zeros(xyz.shape[0], 1, 3)
        else:
            centers = gather(xyz, farthest_point_sample(xyz, self.n_centers))  # [b, m, 3]
            neighbours = ball_query(xyz, centers, self.radius, self.k)  # [b, m, k]
            rel_xyz = gather(xyz, neighbours) - centers[:, :, None]  # [b, m, k, 3]
            grouped = rel_xyz if features is None else torch.cat([rel_xyz, gather(features, neighbours)], -1)
        h = self.mlp(grouped.permute(0, 3, 1, 2))  # [b, c, m, k]
        return centers, h.amax(-1).transpose(1, 2)  # [b, m, c]


class PointNet2(nn.Module):
    """3 set abstraction levels -> MLP head"""

    def __init__(self, dims: dict, dropout: float = 0.4, n_classes: int = 10) -> None:
        super().__init__()
        self.sa1 = SetAbstraction(256, 0.2, 32, 0, [64, 64, 128])
        self.sa2 = SetAbstraction(64, 0.4, 64, 128, [128, 128, 256])
        self.sa3 = SetAbstraction(None, 0.0, 0, 256, [256, 512, 1024])
        self.head = nn.Sequential(
            nn.Linear(1024, 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256, bias=False), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )  # fmt: skip

    def forward(self, inputs: dict) -> torch.Tensor:
        xyz = inputs["points"]
        xyz = xyz if xyz.dtype == torch.float64 else xyz.float()  # no bf16 for cdist / FPS
        xyz1, features1 = self.sa1(xyz, None)
        xyz2, features2 = self.sa2(xyz1, features1)
        _, global_features = self.sa3(xyz2, features2)
        return self.head(global_features[:, 0])
