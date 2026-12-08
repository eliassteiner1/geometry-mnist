"""Stage 03: learning per-pair things.

stage03_ver03 KnnRegionPairformer (feature sets knn_regions / knn_regions_raw): sparse fine pairs, dense coarse pairs.
  1. fine level: point tokens h_i, persistent kNN edge states e_ij, edge-aware attention over the k neighbours
     (stage03_ver01 style)
  2. pooling: the chain is cut into R regions of n/R consecutive points (uses chain order)
       region token   = mean of its point tokens
       region pair AB = sum over all fine edges (i in A, j in B) of Linear(e_ij) (+ edge count) + region geometry
  3. coarse level (coarse_mode):
       pairformer  (default) stage03_ver02's Pairformer blocks on R tokens, R x R pairs
       notri       same blocks without the triangle multiplications (pairs never combine with each other)
       tokens      no pair grid: edge states mean-pooled into region tokens, plain transformer with a learned
                   per-head bias per region offset
     use_coarse=False: read out directly after the fine level.
  Readout: mean of region tokens, mean and max over the region pair grid.
  Exactly invariant to rotation/translation and to cyclic shifts by a multiple of the region size.
"""

import torch
import torch.nn as nn
from knotml_commons.features import gather_nodes

from .pairformer_blocks import NoTriBlock, PairformerBlock, Transition, zero_init


def mlp(c_in: int, c_out: int) -> nn.Sequential:
    """Linear -> GELU -> Linear"""
    return nn.Sequential(nn.Linear(c_in, c_out), nn.GELU(), nn.Linear(c_out, c_out))


class SparseEdgeLayer(nn.Module):
    """stage03_ver01's learned-pair layer restricted to the k nearest neighbours, with a persistent edge state.

    e_ij += MLP(e_ij + A h_i + B h_j),  a_ij = softmax over the k neighbours of Linear(e_ij),
    h_i += Out(sum_j a_ij (V h_j + W e_ij)),  then a feed-forward.   (A, B, V, W = attributes a, b, v, edge_val)
    """

    def __init__(self, point_dim: int, edge_dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, point_dim // n_heads
        self.norm_h = nn.LayerNorm(point_dim)
        self.a = nn.Linear(point_dim, edge_dim)
        self.b = nn.Linear(point_dim, edge_dim, bias=False)
        self.edge_mlp = nn.Sequential(
            nn.LayerNorm(edge_dim), nn.Linear(edge_dim, 2 * edge_dim), nn.GELU(), nn.Linear(2 * edge_dim, edge_dim)
        )
        self.to_logits = nn.Linear(edge_dim, n_heads)
        self.v = nn.Linear(point_dim, point_dim)
        self.edge_val = nn.Linear(edge_dim, point_dim, bias=False)
        self.out = nn.Linear(point_dim, point_dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(point_dim), nn.Linear(point_dim, 4 * point_dim), nn.GELU(), nn.Linear(4 * point_dim, point_dim)
        )

    def forward(self, h: torch.Tensor, e: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, k = idx.shape
        h_norm = self.norm_h(h)
        e = e + self.edge_mlp(e + self.a(h_norm)[:, :, None] + gather_nodes(self.b(h_norm), idx))
        att = self.to_logits(e).softmax(dim=2)  # [b, n, k, heads], normalised over the k neighbours
        values = gather_nodes(self.v(h_norm), idx) + self.edge_val(e)
        values = values.view(b, n, k, self.n_heads, self.head_dim)
        out = torch.einsum("bnkh,bnkhd->bnhd", att, values).reshape(b, n, -1)
        h = h + self.out(out)
        return h + self.ffn(h), e


class TokenBlock(nn.Module):
    """ablation: gated transformer block on region tokens with a learned bias per head and cyclic region offset"""

    def __init__(self, token_dim: int, n_heads: int, n_regions: int) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, token_dim // n_heads
        self.norm = nn.LayerNorm(token_dim)
        self.qkv = nn.Linear(token_dim, 3 * token_dim)
        self.rel = nn.Parameter(torch.zeros(n_heads, n_regions))  # bias for the offset (j - i) mod R
        regions = torch.arange(n_regions)
        self.register_buffer("offsets", (regions[None, :] - regions[:, None]) % n_regions, persistent=False)
        self.gate = nn.Linear(token_dim, token_dim)
        self.out = zero_init(nn.Linear(token_dim, token_dim))
        self.trans = Transition(token_dim)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        b, n, token_dim = s.shape
        s_norm = self.norm(s)
        q, k, v = self.qkv(s_norm).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        bias = self.rel[:, self.offsets][None]  # [1, heads, R, R]
        out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        s = s + self.out(self.gate(s_norm).sigmoid() * out.transpose(1, 2).reshape(b, n, token_dim))
        return s + self.trans(s)


class KnnRegionPairformer(nn.Module):
    """fine kNN graph layers -> pooling into chain regions -> coarse blocks -> readout (see the module docstring)"""

    def __init__(
        self, dims: dict, point_dim: int = 128, edge_dim: int = 32, n_fine_layers: int = 3, token_dim: int = 128,
        pair_dim: int = 64, n_coarse_blocks: int = 6, n_heads: int = 8, use_coarse: bool = True,
        coarse_mode: str = "pairformer", n_classes: int = 10,
    ) -> None:  # fmt: skip
        super().__init__()
        n_regions = dims["region_pairs"][0]
        self.n_regions, self.pair_dim, self.use_coarse, self.coarse_mode = n_regions, pair_dim, use_coarse, coarse_mode
        self.embed_h = mlp(dims["tokens"][-1], point_dim)
        self.embed_e = mlp(dims["edges"][-1], edge_dim)
        self.fine = nn.ModuleList(SparseEdgeLayer(point_dim, edge_dim, n_heads) for _ in range(n_fine_layers))
        if not use_coarse:  # ablation: read out directly from the fine level (point tokens + kNN edges)
            self.norm_h, self.norm_e = nn.LayerNorm(point_dim), nn.LayerNorm(edge_dim)
            self.head = nn.Sequential(
                nn.Linear(point_dim + 2 * edge_dim, token_dim), nn.GELU(), nn.Linear(token_dim, n_classes)
            )
            return
        self.pool_s = nn.Sequential(nn.LayerNorm(point_dim), nn.Linear(point_dim, token_dim))
        if coarse_mode == "tokens":  # ablation: edges pooled into the region tokens, no pair grid
            self.pool_e_tok = nn.Sequential(nn.LayerNorm(edge_dim), nn.Linear(edge_dim, token_dim))
            self.blocks = nn.ModuleList(TokenBlock(token_dim, n_heads, n_regions) for _ in range(n_coarse_blocks))
            self.norm_s = nn.LayerNorm(token_dim)
            self.head = nn.Sequential(nn.Linear(2 * token_dim, token_dim), nn.GELU(), nn.Linear(token_dim, n_classes))
            return
        self.pool_e = nn.Sequential(nn.LayerNorm(edge_dim), nn.Linear(edge_dim, pair_dim))
        self.count = nn.Linear(1, pair_dim, bias=False)  # embeds the number of edges between two regions
        self.embed_z = mlp(dims["region_pairs"][-1], pair_dim)
        self.s_to_z = nn.Linear(token_dim, 2 * pair_dim, bias=False)
        block = {"pairformer": PairformerBlock, "notri": NoTriBlock}[coarse_mode]
        self.blocks = nn.ModuleList(
            block(token_dim, pair_dim, n_heads, triangle_dim=pair_dim) for _ in range(n_coarse_blocks)
        )
        self.norm_s, self.norm_z = nn.LayerNorm(token_dim), nn.LayerNorm(pair_dim)
        self.head = nn.Sequential(
            nn.Linear(token_dim + 2 * pair_dim, token_dim), nn.GELU(), nn.Linear(token_dim, n_classes)
        )

    def forward(self, inputs: dict) -> torch.Tensor:
        idx = inputs["edge_idx"]
        h, e = self.embed_h(inputs["tokens"]), self.embed_e(inputs["edges"])
        for layer in self.fine:
            h, e = layer(h, e, idx)
        if not self.use_coarse:
            return self.fine_readout(h, e)
        s = self.pool_points_to_regions(h)
        if self.coarse_mode == "tokens":
            return self.token_only_coarse(s, e)
        z = self.pool_edges_to_region_pairs(e, idx)
        from_a, from_b = self.s_to_z(s).chunk(2, -1)
        z = z.to(s.dtype) + self.embed_z(inputs["region_pairs"]) + from_a[:, :, None] + from_b[:, None, :]
        for block in self.blocks:
            s, z = block(s, z)
        z_norm = self.norm_z(z)
        return self.head(torch.cat([self.norm_s(s).mean(1), z_norm.mean((1, 2)), z_norm.amax((1, 2))], -1))

    def fine_readout(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """ablation use_coarse=False: mean of the point tokens, mean + max of the edge states"""
        e_norm = self.norm_e(e)
        return self.head(torch.cat([self.norm_h(h).mean(1), e_norm.mean((1, 2)), e_norm.amax((1, 2))], -1))

    def pool_points_to_regions(self, h: torch.Tensor) -> torch.Tensor:
        """[b, n, point_dim] -> region tokens [b, R, token_dim], mean over each run of n/R consecutive points"""
        b, n, _ = h.shape
        return self.pool_s(h).view(b, self.n_regions, n // self.n_regions, -1).mean(2)

    def token_only_coarse(self, s: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """ablation coarse_mode='tokens': add the mean of all edges leaving a region, then a plain transformer"""
        b, n, k, _ = e.shape
        R = self.n_regions
        s = s + self.pool_e_tok(e).view(b, R, (n // R) * k, -1).mean(2)
        for block in self.blocks:
            s = block(s)
        s_norm = self.norm_s(s)
        return self.head(torch.cat([s_norm.mean(1), s_norm.amax(1)], -1))

    def pool_edges_to_region_pairs(self, e: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """kNN edge states [b, n, k, edge_dim] -> region pair grid [b, R, R, pair_dim].

        z_AB = (sum of the projected states of all edges from region A to region B + embedded edge count) / (n/R)
        """
        b, n, k = idx.shape
        R, region_size = self.n_regions, n // self.n_regions
        region_of_point = torch.arange(n, device=idx.device) // region_size
        # flat index A * R + B of the region pair every edge falls into
        pair_of_edge = (region_of_point[None, :, None] * R + idx // region_size).reshape(b, n * k)
        edge_states = self.pool_e(e).reshape(b, n * k, self.pair_dim)
        edge_states = edge_states if edge_states.dtype == torch.float64 else edge_states.float()  # sum in >= fp32
        z = edge_states.new_zeros(b, R * R, self.pair_dim)
        z = z.scatter_add_(1, pair_of_edge[..., None].expand_as(edge_states), edge_states)
        ones = torch.ones_like(pair_of_edge, dtype=edge_states.dtype)
        edge_count = edge_states.new_zeros(b, R * R).scatter_add_(1, pair_of_edge, ones)
        z = z / region_size + self.count(edge_count[..., None] / region_size)
        return z.view(b, R, R, self.pair_dim)
