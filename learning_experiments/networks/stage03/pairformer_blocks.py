"""Stage 03: learning per-pair things.

Pairformer blocks (AlphaFold-style), used by stage03_ver02 DensePairformer and stage03_ver03 KnnRegionPairformer.
See dense_pairformer.py for what one block does. Notation: s = token states [b, n, token_dim],
z = pair states [b, n, n, pair_dim].

Every block's last linear layer starts at zero, so a freshly initialised block is the identity (residual only).
RMSNorm instead of LayerNorm on the pair grid: ~2x faster for 32-channel rows.
"""

import torch
import torch.nn as nn


def zero_init(layer: nn.Linear) -> nn.Linear:
    """set weight and bias to 0, so the residual branch starts switched off"""
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class TriangleMultiplication(nn.Module):
    """AlphaFold2 Alg. 11/12: every pair is updated from all pairs that share one of its points.

    outgoing: z_ij += sum_k a_ik * b_jk     incoming: z_ij += sum_k a_ki * b_kj     (a, b: gated projections of z)
    """

    def __init__(self, pair_dim: int, hidden_dim: int, outgoing: bool) -> None:
        super().__init__()
        self.outgoing = outgoing
        self.norm_in = nn.RMSNorm(pair_dim)
        self.ab = nn.Linear(pair_dim, 2 * hidden_dim)
        self.ab_gate = nn.Linear(pair_dim, 2 * hidden_dim)
        self.norm_out = nn.RMSNorm(hidden_dim)
        self.out = zero_init(nn.Linear(hidden_dim, pair_dim))
        self.gate = nn.Linear(pair_dim, pair_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_norm = self.norm_in(z)
        a, b = (self.ab(z_norm) * self.ab_gate(z_norm).sigmoid()).chunk(2, -1)
        pattern = "bikc,bjkc->bijc" if self.outgoing else "bkic,bkjc->bijc"
        combined = torch.einsum(pattern, a, b) / z.shape[1]  # mean instead of sum over k: independent of n
        return self.gate(z_norm).sigmoid() * self.out(self.norm_out(combined))


class Transition(nn.Module):
    """feed-forward MLP applied to every token (or pair) separately"""

    def __init__(self, c: int, mult: int = 4, norm=nn.LayerNorm) -> None:
        super().__init__()
        self.net = nn.Sequential(norm(c), nn.Linear(c, mult * c), nn.GELU(), zero_init(nn.Linear(mult * c, c)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionPairBias(nn.Module):
    """gated token self-attention; each head's logits get an additive bias Linear(z_ij)"""

    def __init__(self, token_dim: int, pair_dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, token_dim // n_heads
        self.norm_s = nn.LayerNorm(token_dim)
        self.norm_z = nn.RMSNorm(pair_dim)
        self.qkv = nn.Linear(token_dim, 3 * token_dim)
        self.bias = nn.Linear(pair_dim, n_heads, bias=False)
        self.gate = nn.Linear(token_dim, token_dim)
        self.out = zero_init(nn.Linear(token_dim, token_dim))

    def forward(self, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        b, n, token_dim = s.shape
        s_norm = self.norm_s(s)
        q, k, v = self.qkv(s_norm).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)  # [b, h, n, dh]
        bias = self.bias(self.norm_z(z)).permute(0, 3, 1, 2)  # [b, h, i, j]
        out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        out = out.transpose(1, 2).reshape(b, n, token_dim)
        return self.out(self.gate(s_norm).sigmoid() * out)


class OuterProduct(nn.Module):
    """tokens -> pairs: z_ij += W (a_i * b_j), a and b are projections of the tokens"""

    def __init__(self, token_dim: int, pair_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(token_dim)
        self.ab = nn.Linear(token_dim, 2 * hidden_dim)
        self.out = zero_init(nn.Linear(hidden_dim, pair_dim))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        a, b = self.ab(self.norm(s)).chunk(2, -1)
        return self.out(a[:, :, None, :] * b[:, None, :, :])


class PairformerBlock(nn.Module):
    """pairs: 2 triangle multiplications + transition; tokens: pair-biased attention + transition; tokens -> pairs"""

    def __init__(self, token_dim: int, pair_dim: int, n_heads: int, triangle_dim: int) -> None:
        super().__init__()
        self.tri_out = TriangleMultiplication(pair_dim, triangle_dim, outgoing=True)
        self.tri_in = TriangleMultiplication(pair_dim, triangle_dim, outgoing=False)
        self.pair_trans = Transition(pair_dim, norm=nn.RMSNorm)
        self.att = AttentionPairBias(token_dim, pair_dim, n_heads)
        self.tok_trans = Transition(token_dim)
        self.outer = OuterProduct(token_dim, pair_dim)

    def forward(self, s: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = z + self.tri_out(z)
        z = z + self.tri_in(z)
        z = z + self.pair_trans(z)
        s = s + self.att(s, z)
        s = s + self.tok_trans(s)
        z = z + self.outer(s)
        return s, z


class NoTriBlock(PairformerBlock):
    """ablation: Pairformer block without the triangle multiplications (pairs never combine with each other)"""

    def __init__(self, token_dim: int, pair_dim: int, n_heads: int, triangle_dim: int) -> None:
        super().__init__(token_dim, pair_dim, n_heads, triangle_dim)
        del self.tri_out, self.tri_in

    def forward(self, s: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = z + self.pair_trans(z)
        s = s + self.att(s, z)
        s = s + self.tok_trans(s)
        z = z + self.outer(s)
        return s, z
