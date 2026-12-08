"""Stage 01: strong handcrafted features (the Gauss map) + a learnable network. Shows the dataset CAN be learned.

stage01_ver02 GaussPairTransformer (feature set gauss_pairs): transformer over the chain, cyclic RoPE,
  tokens = bend/dihedral angles at 3 scales. The 4 Gauss-map channels are embedded once by an MLP and used
  in every layer twice (Graphormer / edge-augmented style):
    - as an additive attention bias per head
    - as a value term: out_i += W_h * sum_j att_ij * pair_ij   (lets crossing info flow into the tokens)
  The same network without the pair path is stage02_ver01 (PlainTransformer).
"""

import math

import torch
import torch.nn as nn
from knotml_commons.layers import apply_rope, cyclic_rope


class PairAttentionLayer(nn.Module):
    """pre-norm transformer layer whose attention reads the pair features (bias + value term)"""

    def __init__(self, dim: int, n_heads: int, pair_dim: int) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.pair_bias = nn.Linear(pair_dim, n_heads)
        self.pair_val = nn.Parameter(torch.randn(n_heads, pair_dim, self.head_dim) / math.sqrt(pair_dim))
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, pairs: torch.Tensor, rope: tuple) -> torch.Tensor:
        b, n, dim = x.shape
        q, k, v = (
            self.qkv(self.norm1(x)).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        )  # [b, h, n, dh]
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        att = (logits + self.pair_bias(pairs).permute(0, 3, 1, 2)).softmax(-1)  # [b, h, i, j]
        out = att @ v
        pair_summary = torch.einsum("bhij,bijc->bhic", att, pairs)  # attention-weighted pair features per token
        out = out + torch.einsum("bhic,hcd->bhid", pair_summary, self.pair_val)
        x = x + self.out(out.transpose(1, 2).reshape(b, n, dim))
        return x + self.ffn(self.norm2(x))


class GaussPairTransformer(nn.Module):
    """token MLP -> pair-attention layers -> mean over tokens -> classes"""

    def __init__(
        self, dims: dict, dim: int = 192, n_heads: int = 6, n_layers: int = 6, pair_dim: int = 32, n_classes: int = 10
    ) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(dims["tokens"][-1], dim), nn.GELU(), nn.Linear(dim, dim))
        self.pair_embed = nn.Sequential(
            nn.Linear(dims["pairs"][-1], pair_dim), nn.GELU(), nn.Linear(pair_dim, pair_dim), nn.LayerNorm(pair_dim)
        )
        self.layers = nn.ModuleList(PairAttentionLayer(dim, n_heads, pair_dim) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)
        self.head_dim = dim // n_heads

    def forward(self, inputs: dict) -> torch.Tensor:
        x = self.embed(inputs["tokens"])
        pairs = self.pair_embed(inputs["pairs"])
        rope = cyclic_rope(x.shape[1], self.head_dim, x.device)
        for layer in self.layers:
            x = layer(x, pairs, rope)
        return self.head(self.norm(x).mean(1))
