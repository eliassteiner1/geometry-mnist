"""Stage 03: learning per-pair things.

stage03_ver02 DensePairformer (feature set dense_invariant): full, persistent n x n pair representation,
  AlphaFold-style.
  tokens s_i [b, n, token_dim], pairs z_ij [b, n, n, pair_dim] (own residual stream). One block:
    pairs:  z += TriangleMultiplication(outgoing)   z_ij <- sum_k a_ik * b_jk   (pairs (i,k), (j,k) share the point k)
            z += TriangleMultiplication(incoming)   z_ij <- sum_k a_ki * b_kj
            z += PairTransition                      MLP on every pair separately
    tokens: s += Attention with pair bias            logits_ij = q_i . k_j + Linear(z_ij)
            s += Transition                          MLP on every token
    bridge: z += OuterProduct(s)                     tokens write back into the pairs (a_i * b_j, projected)
  Readout: mean over tokens and mean (pair_max_pool: + max) over pairs -> MLP. Stays at chance.
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .pairformer_blocks import PairformerBlock


class DensePairformer(nn.Module):
    """token / pair embeddings -> Pairformer blocks -> pooled tokens + pairs -> MLP"""

    def __init__(
        self, dims: dict, token_dim: int = 128, pair_dim: int = 32, n_blocks: int = 6, n_heads: int = 8,
        triangle_dim: int = 32, pair_max_pool: bool = False, use_checkpoint: bool = False, n_classes: int = 10,
    ) -> None:  # fmt: skip
        super().__init__()
        self.pair_max_pool = pair_max_pool  # readout: mean over pairs (default) or mean + max
        self.use_checkpoint = use_checkpoint  # recompute block activations in backward: less memory, ~35% slower
        self.embed_s = nn.Sequential(
            nn.Linear(dims["tokens"][-1], token_dim), nn.GELU(), nn.Linear(token_dim, token_dim)
        )
        self.embed_z = nn.Sequential(nn.Linear(dims["pairs"][-1], pair_dim), nn.GELU(), nn.Linear(pair_dim, pair_dim))
        self.s_to_z = nn.Linear(token_dim, 2 * pair_dim, bias=False)  # z_ij += A s_i + B s_j at the start
        self.blocks = nn.ModuleList(
            PairformerBlock(token_dim, pair_dim, n_heads, triangle_dim) for _ in range(n_blocks)
        )
        self.norm_s, self.norm_z = nn.LayerNorm(token_dim), nn.RMSNorm(pair_dim)
        readout_dim = token_dim + (2 if pair_max_pool else 1) * pair_dim
        self.head = nn.Sequential(nn.Linear(readout_dim, token_dim), nn.GELU(), nn.Linear(token_dim, n_classes))

    def forward(self, inputs: dict) -> torch.Tensor:
        s = self.embed_s(inputs["tokens"])
        from_i, from_j = self.s_to_z(s).chunk(2, -1)
        z = self.embed_z(inputs["pairs"]) + from_i[:, :, None, :] + from_j[:, None, :, :]
        for block in self.blocks:
            if self.training and self.use_checkpoint:  # the pair grid is too big to store 6x for the backward pass
                s, z = checkpoint(block, s, z, use_reentrant=False)
            else:
                s, z = block(s, z)
        z_norm = self.norm_z(z)
        pooled_pairs = [z_norm.mean((1, 2)), z_norm.amax((1, 2))] if self.pair_max_pool else [z_norm.mean((1, 2))]
        return self.head(torch.cat([self.norm_s(s).mean(1), *pooled_pairs], -1))
