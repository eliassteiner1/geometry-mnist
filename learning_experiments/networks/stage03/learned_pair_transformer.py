"""Stage 03: learning per-pair things.

stage03_ver01 LearnedPairTransformer (feature set raw_pairs): pair features are LEARNED and recomputed in every layer.
  No hand-made geometric features. Every layer:
      e_ij = MLP( LN( A h_i + B h_j + C geom_ij ) )      learned pair feature from the current token states
      a_ij = softmax_j( Linear(e_ij) )                   per head: the pair decides whom i listens to
      out_i = sum_j a_ij * ( V h_j + W e_ij )            ... and part of what i hears
  So the non-linear pairwise computation happens per pair BEFORE aggregation (the bottleneck of plain attention).
  Exactly invariant to the chain's start point; rotations only via augmentation (raw vectors).
"""

import math

import torch
import torch.nn as nn


class LearnedPairLayer(nn.Module):
    """one layer of the formulas above (attribute names a, b, c, v, pair_val = A, B, C, V, W), then a feed-forward"""

    def __init__(self, dim: int, n_heads: int, pair_dim: int, geom_dim: int, dropout: float) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.a = nn.Linear(dim, pair_dim)
        self.b = nn.Linear(dim, pair_dim, bias=False)
        self.c = nn.Linear(geom_dim, pair_dim, bias=False)
        self.pair_mlp = nn.Sequential(nn.LayerNorm(pair_dim), nn.GELU(), nn.Linear(pair_dim, pair_dim), nn.GELU(),
                                      nn.Linear(pair_dim, pair_dim))  # fmt: skip
        self.to_logits = nn.Linear(pair_dim, n_heads)
        self.v = nn.Linear(dim, dim)
        self.pair_val = nn.Parameter(torch.randn(n_heads, pair_dim, self.head_dim) / math.sqrt(pair_dim))
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, geom: torch.Tensor) -> torch.Tensor:
        b, n, dim = x.shape
        h = self.norm1(x)
        pair = self.pair_mlp(self.a(h)[:, :, None] + self.b(h)[:, None, :] + self.c(geom))  # e_ij [b, i, j, pair_dim]
        att = self.to_logits(pair).softmax(dim=2)  # [b, i, j, heads], normalised over j
        values = self.v(h).view(b, n, self.n_heads, self.head_dim)
        out = torch.einsum("bijh,bjhd->bihd", att, values)
        out = out + torch.einsum("bijh,bijc,hcd->bihd", att, pair, self.pair_val)
        x = x + self.out(out.reshape(b, n, dim))
        return x + self.ffn(self.norm2(x))


class LearnedPairTransformer(nn.Module):
    """token MLP -> learned-pair layers -> mean over tokens -> classes"""

    def __init__(
        self, dims: dict, dim: int = 128, n_heads: int = 8, n_layers: int = 6, pair_dim: int = 32,
        dropout: float = 0.1, n_classes: int = 10,
    ) -> None:  # fmt: skip
        super().__init__()
        token_in, geom_dim = dims["tokens"][-1], dims["pairs"][-1]
        self.embed = nn.Sequential(nn.Linear(token_in, dim), nn.GELU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(
            LearnedPairLayer(dim, n_heads, pair_dim, geom_dim, dropout) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, inputs: dict) -> torch.Tensor:
        x = self.embed(inputs["tokens"])
        for layer in self.layers:
            x = layer(x, inputs["pairs"])
        return self.head(self.norm(x).mean(1))
