"""Stage 02: away from handcrafted features, plain transformers over chain order. Attention is the bottleneck.

PlainTransformer: tokens -> MLP embedding -> pre-norm transformer layers with cyclic RoPE -> mean -> classes.
Plain dot-product attention, no pair input: each pair only gets the single scalar q_i . k_j.
Cyclic RoPE + mean pooling make the network exactly invariant to the chain's start point.

stage02_ver01 (feature set angles_xyz): tokens = bend/dihedral angles at 3 scales + normalised xyz
       (rotation-augmented)
stage02_ver02 (feature set distance_rows, embed_norm=True): token i = distances to all other points, ordered by
       chain offset, at 3 exponential scales. Rotation/translation/mirror invariant; no Gauss map, crossing
       handedness is only implicit in the distances. embed_norm adds a LayerNorm on the raw rows before the MLP.
Compare stage01_ver02: the same network with the Gauss map as attention bias.
"""

import math

import torch
import torch.nn as nn
from knotml_commons.layers import apply_rope, cyclic_rope


class AttentionLayer(nn.Module):
    """pre-norm transformer layer: multi-head self-attention with RoPE, then a feed-forward MLP"""

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, rope: tuple) -> torch.Tensor:
        b, n, dim = x.shape
        q, k, v = (
            self.qkv(self.norm1(x)).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        )  # [b, h, n, dh]
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        att = ((q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)).softmax(-1)
        x = x + self.out((att @ v).transpose(1, 2).reshape(b, n, dim))
        return x + self.ffn(self.norm2(x))


class PlainTransformer(nn.Module):
    """token MLP -> attention layers -> mean over tokens -> classes"""

    def __init__(
        self, dims: dict, dim: int = 192, n_heads: int = 6, n_layers: int = 6, embed_norm: bool = False,
        n_classes: int = 10,
    ) -> None:  # fmt: skip
        super().__init__()
        token_in = dims["tokens"][-1]
        input_norm = [nn.LayerNorm(token_in)] if embed_norm else []
        self.embed = nn.Sequential(*input_norm, nn.Linear(token_in, dim), nn.GELU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(AttentionLayer(dim, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)
        self.head_dim = dim // n_heads

    def forward(self, inputs: dict) -> torch.Tensor:
        x = self.embed(inputs["tokens"])
        rope = cyclic_rope(x.shape[1], self.head_dim, x.device)
        for layer in self.layers:
            x = layer(x, rope)
        return self.head(self.norm(x).mean(1))
