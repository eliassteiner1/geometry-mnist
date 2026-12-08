"""Small building blocks used by more than one network file."""

import math

import torch


def cyclic_rope(n: int, head_dim: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin [n, head_dim / 2] of a rotary position embedding that is exactly n-periodic.

    Frequencies are the integers 1 .. head_dim/2 (in turns per chain), so position n is the same as position 0.
    Attention then only sees the index difference (i - j) mod n -> invariant to where the closed chain "starts".
    Computed in fp32, so the invariance holds up to ~1e-9 rather than ~1e-15.
    """
    freqs = torch.arange(1, head_dim // 2 + 1, device=device, dtype=torch.float32)
    positions = torch.arange(n, device=device, dtype=torch.float32)
    angle = 2 * math.pi * positions[:, None] * freqs[None] / n  # [n, head_dim/2]
    return angle.cos(), angle.sin()


def apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """rotate each consecutive channel pair (t[2m], t[2m+1]) of t [..., n, head_dim] by its position's angle"""
    even, odd = t[..., ::2], t[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)
