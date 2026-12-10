"""Stage 04: refining / exploring the kNN region Pairformer (stage03_ver03). Self-contained: the fine layer and the
Pairformer blocks are copies of stage03's, so this file can change without touching the logged stage 03 networks.

PooledPairformer (feature set canonical):
  1. fine level: as #03_03 (persistent kNN edge states, edge-aware attention over the k neighbours), but the point
     tokens start as ONE learned vector: all geometry comes in on the edges
  2. pooling, one formula for every variant: an assignment S [b, n, R] (S_iA = how much point i belongs to cluster A)
       cluster token  s_A  = sum_i S_iA h_i / sum_i S_iA
       cluster pair   z_AB = sum over edges i->j of S_iA S_jB Linear(e_ij) / (n/R)  + embedded edge weight
                             + Linear(log-RBF(centroid distance), log-RBF(mean geodesic distance))
     pooling (how S is made):
       geodesic_fps   farthest point sampling by delta, every point to its nearest centre (by delta)
       euclidean_fps  the same by Euclidean distance d (no chain order)
       seeded_soft    centres by Euclidean FPS, then a learned soft assignment
                        S_iA = softmax over A of ( -(d(i, c_A) / sigma)^2 + q(h_i) . k(h_cA) / sqrt(dim) )
                      d(i, c_A): distance of point i to centre A; sigma: learned length scale (starts at 0.01, the
                      tube diameter); q, k: learned projections of the point states (k starts at 0, so training
                      starts from a soft version of euclidean_fps). The score can move points out of clusters that
                      straddle distant chain parts. (A plain learned softmax collapsed: all points in one cluster.)
                      score_max: bound the score to score_max * tanh(q . k / sqrt(dim)), so it can only correct the
                      distance prior, not override it; learn_sigma=False keeps sigma at 0.01. (Unbounded with a
                      learned sigma, #04_03 partly collapsed: sigma doubled, ~18 of 32 clusters used, more
                      straddling than euclidean_fps.)
       graph_soft     centres by Euclidean FPS, then cluster membership spreads from the centres along the kNN
                      edges ("roads"), whose lengths are learned:
                        l_ij = softplus(Linear(e_ij))       road length of edge i->j from its learned edge state
                        L^0_iA = 0 if i is centre A, else -inf
                        L^(t+1)_iA = logsumexp over j in {i} + kNN(i) of (L^t_jA - l_ij / tau)   (l_ii = 0)
                        S_iA = softmax over A of L^T_iA     (T = n_hops rounds)
                      L_iA ~ -(length of the cheapest road path from centre A to point i) / tau, smoothed over paths.
                      tau: fixed temperature (how much one extra unit of road length costs). The Linear starts at 0
                      with all lengths 1, so training starts from "nearest centre in kNN-graph hops". Membership can
                      only travel along roads, so a far centre cannot take over a point without a cheap path to it.
                      balance (rho > 0): before the final softmax, balance_iters rounds of soft (unbalanced) Sinkhorn:
                        rows:    S_iA <- S_iA / sum_B S_iB                (every point distributes 1)
                        columns: S_iA <- S_iA * ((n/R) / m_A)^rho,  m_A = sum_i S_iA   (soft size of cluster A)
                      rho = 1: all clusters pushed to n/R points; rho = 0: off. A soft prior that every cluster token
                      summarises a similar share of the points (no assumption about the geometry). (#04_04 without
                      it: clusters merged to ~20 used, up to 58 points, around epochs 9-12.)
                      balance_cap (c): only trim, and only clusters above c * n/R points:
                        columns: S_iA <- S_iA * min(1, c (n/R) / m_A)^rho
                      Normal clusters stay untouched, only outliers are pulled back. (Two-sided balancing, even at
                      rho = 0.1, flips near-tied points at the start: straddling 41% -> 69%; the cap leaves the start
                      unchanged.)
                      road_min: lower bound on every road, l_ij = road_min + softplus(Linear(e_ij)), starting at 1 as
                      before. Against blurring: with all roads ~0.5, every point spreads over ~20 of 32 clusters
                      (#04_06 and #04_06_rho01 went through such a phase with perfectly balanced sizes); roads >= 0.8
                      keep it below ~9 (all roads 1: ~5.7). Roads can still grow freely, so sharp solutions stay.
                      path_temp (gamma): separates "what length costs" (tau) from "how much many parallel routes
                      count":  L^(t+1)_iA = gamma * logsumexp over j of ((L^t_jA - l_ij / tau) / gamma)
                      gamma = 1: as above; gamma -> 0: hard shortest path (only the cheapest route counts). Blurring
                      comes from path counting: with uniform roads it sets in once l / tau ~ ln(branching ~16), i.e.
                      l ~ 0.55 at tau = 0.2; a smaller gamma removes that without restricting the roads.
  3. coarse level: 6 Pairformer blocks on R cluster tokens and the R x R pair grid (no positional encoding, so the
     cluster order does not matter)
  Readout: mean of the cluster tokens, mean and max over the pair grid.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from knotml_commons.features import N_LOG_RBF, gather_nodes, log_rbf_encoding

STRADDLE_DELTA = 0.1  # diagnostics: a cluster "straddles" if two of its points are > 0.1 apart along the chain


# ======================================================================================================================
# building blocks (copies of stage03's)
# ======================================================================================================================


def mlp(c_in: int, c_out: int) -> nn.Sequential:
    """Linear -> GELU -> Linear"""
    return nn.Sequential(nn.Linear(c_in, c_out), nn.GELU(), nn.Linear(c_out, c_out))


def zero_init(layer: nn.Linear) -> nn.Linear:
    """set weight and bias to 0, so the residual branch starts switched off"""
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class SparseEdgeLayer(nn.Module):
    """learned-pair layer on the k nearest neighbours with a persistent edge state.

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


# ======================================================================================================================
# assignments (pooling)
# ======================================================================================================================


def farthest_point_sampling(dist: torch.Tensor, n_centres: int) -> torch.Tensor:
    """dist [b, n, n] -> [b, R] centre indices. Starts at point 0 (random during training: the chain is rolled),
    then repeatedly adds the point farthest from all centres chosen so far."""
    b = dist.shape[0]
    batch = torch.arange(b, device=dist.device)
    centres = torch.zeros(b, n_centres, dtype=torch.long, device=dist.device)
    to_nearest_centre = dist[:, 0].clone()  # [b, n]
    for c in range(1, n_centres):
        centres[:, c] = to_nearest_centre.argmax(1)
        to_nearest_centre = torch.minimum(to_nearest_centre, dist[batch, centres[:, c]])
    return centres


def nearest_centre_assignment(dist: torch.Tensor, centres: torch.Tensor) -> torch.Tensor:
    """-> one-hot S [b, n, R]: every point belongs to its nearest centre (Voronoi cells; ties -> earlier centre)"""
    n, n_centres = dist.shape[1], centres.shape[1]
    to_centres = dist.gather(2, centres[:, None, :].expand(-1, n, -1))  # [b, n, R]
    return F.one_hot(to_centres.argmin(2), n_centres).to(dist.dtype)


def euclidean_distances(positions: torch.Tensor) -> torch.Tensor:
    """[b, n, 3] -> [b, n, n]; only used without gradient (centre selection and distances to the centres)"""
    return torch.cdist(positions, positions)


# ======================================================================================================================
# network
# ======================================================================================================================


class PooledPairformer(nn.Module):
    """fine kNN graph layers -> pooling by an assignment S -> coarse Pairformer blocks -> readout (module docstring)"""

    def __init__(
        self, dims: dict, pooling: str = "geodesic_fps", n_clusters: int = 32, point_dim: int = 128,
        edge_dim: int = 32, n_fine_layers: int = 3, token_dim: int = 128, pair_dim: int = 64, n_coarse_blocks: int = 6,
        n_heads: int = 8, score_dim: int = 32, score_max: float | None = None, learn_sigma: bool = True,
        n_hops: int = 8, tau: float = 0.2, balance: float = 0.0, balance_iters: int = 3,
        balance_cap: float | None = None, road_min: float = 0.0, path_temp: float = 1.0,
        n_classes: int = 10,
    ) -> None:  # fmt: skip
        super().__init__()
        if pooling not in ("geodesic_fps", "euclidean_fps", "seeded_soft", "graph_soft"):
            raise ValueError(f"unknown pooling {pooling!r}")
        if not 0 <= road_min < 1:
            raise ValueError("road_min must be in [0, 1): roads start at length 1")
        self.pooling, self.n_clusters, self.score_max = pooling, n_clusters, score_max
        self.n_hops, self.tau, self.balance, self.balance_iters = n_hops, tau, balance, balance_iters
        self.balance_cap, self.road_min, self.path_temp = balance_cap, road_min, path_temp
        self.start_token = nn.Parameter(0.02 * torch.randn(point_dim))  # the same for every point
        self.embed_e = mlp(dims["edges"][-1], edge_dim)
        self.fine = nn.ModuleList(SparseEdgeLayer(point_dim, edge_dim, n_heads) for _ in range(n_fine_layers))
        if pooling == "seeded_soft":
            self.query = nn.Sequential(nn.LayerNorm(point_dim), nn.Linear(point_dim, score_dim))
            self.key = nn.Sequential(nn.LayerNorm(point_dim), zero_init(nn.Linear(point_dim, score_dim)))
            log_sigma = torch.tensor(math.log(0.01))  # length scale of the distance term (tube diameter)
            if learn_sigma:
                self.log_sigma = nn.Parameter(log_sigma)
            else:
                self.register_buffer("log_sigma", log_sigma)
            self.last_score_std = 0.0  # diagnostics: spread of the learned score of the last eval forward
        if pooling == "graph_soft":
            self.road = nn.Sequential(nn.LayerNorm(edge_dim), zero_init(nn.Linear(edge_dim, 1)))
            start = 1 - road_min  # softplus(bias) = start: all roads begin at length road_min + start = 1
            nn.init.constant_(self.road[1].bias, math.log(math.expm1(start)))
        self.pool_s = nn.Sequential(nn.LayerNorm(point_dim), nn.Linear(point_dim, token_dim))
        self.pool_e = nn.Sequential(nn.LayerNorm(edge_dim), nn.Linear(edge_dim, pair_dim))
        self.edge_weight = nn.Linear(1, pair_dim, bias=False)  # embeds the (soft) number of edges between clusters
        self.embed_geometry = mlp(2 * N_LOG_RBF, pair_dim)
        self.s_to_z = nn.Linear(token_dim, 2 * pair_dim, bias=False)
        self.blocks = nn.ModuleList(
            PairformerBlock(token_dim, pair_dim, n_heads, triangle_dim=pair_dim) for _ in range(n_coarse_blocks)
        )
        self.norm_s, self.norm_z = nn.LayerNorm(token_dim), nn.LayerNorm(pair_dim)
        self.head = nn.Sequential(
            nn.Linear(token_dim + 2 * pair_dim, token_dim), nn.GELU(), nn.Linear(token_dim, n_classes)
        )

    def forward(self, inputs: dict) -> torch.Tensor:
        h, e, S = self.encode(inputs)
        s, z = self.pool(h, e, S, inputs)
        for block in self.blocks:
            s, z = block(s, z)
        z_norm = self.norm_z(z)
        return self.head(torch.cat([self.norm_s(s).mean(1), z_norm.mean((1, 2)), z_norm.amax((1, 2))], -1))

    def encode(self, inputs: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """fine level + assignment -> point states h, edge states e, S [b, n, R] in >= fp32"""
        idx = inputs["edge_idx"]
        e = self.embed_e(inputs["edges"])
        h = self.start_token.to(e.dtype).expand(*idx.shape[:2], -1)
        for layer in self.fine:
            h, e = layer(h, e, idx)
        return h, e, self.assignment(h, e, inputs)

    def road_lengths(self, e: torch.Tensor) -> torch.Tensor:
        """graph_soft: edge states [b, n, k, edge_dim] -> road lengths l_ij [b, n, k] (> road_min)"""
        return self.road_min + F.softplus(self.road(e).squeeze(-1).float())

    def assignment(self, h: torch.Tensor, e: torch.Tensor, inputs: dict) -> torch.Tensor:
        dtype = pooling_dtype(inputs["positions"])
        with torch.no_grad():
            if self.pooling == "geodesic_fps":
                dist = inputs["geodesic"].to(dtype)
            else:
                dist = euclidean_distances(inputs["positions"].to(dtype))
            centres = farthest_point_sampling(dist, self.n_clusters)  # [b, R]
            if self.pooling in ("geodesic_fps", "euclidean_fps"):
                return nearest_centre_assignment(dist, centres)
        if self.pooling == "graph_soft":
            return self.spread_along_roads(self.road_lengths(e).to(dtype), centres, inputs["edge_idx"])
            to_centres = dist.gather(2, centres[:, None, :].expand(-1, dist.shape[1], -1))  # [b, n, R]
        h_centres = h.gather(1, centres[:, :, None].expand(-1, -1, h.shape[-1]))  # [b, R, point_dim]
        q, k = self.query(h).to(dtype), self.key(h_centres).to(dtype)
        score = q @ k.transpose(1, 2) / math.sqrt(q.shape[-1])  # [b, n, R]
        if self.score_max is not None:
            score = self.score_max * torch.tanh(score / self.score_max)  # ~ unchanged for small scores
        if not self.training:
            self.last_score_std = score.std().item()
        return (-((to_centres / self.log_sigma.exp()) ** 2) + score).softmax(-1)

    def spread_along_roads(self, lengths: torch.Tensor, centres: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """graph_soft: n_hops rounds of soft shortest paths from the centres (module docstring) -> S [b, n, R]"""
        b, n, k = idx.shape
        with torch.autocast("cuda", enabled=False):
            log_membership = torch.full((b, n, self.n_clusters), -1e4, dtype=lengths.dtype, device=lengths.device)
            log_membership.scatter_(1, centres[:, None, :], 0.0)  # L^0[b, centres[b, A], A] = 0: centre A in A
            step_cost = torch.cat([torch.zeros_like(lengths[..., :1]), lengths], -1)[..., None] / self.tau
            for _ in range(self.n_hops):
                partners = torch.cat([log_membership[:, :, None], gather_nodes(log_membership, idx)], 2)
                gamma = self.path_temp  # 1: plain logsumexp over routes; -> 0: only the cheapest route
                log_membership = gamma * (torch.logsumexp((partners - step_cost) / gamma, 2) - math.log(k + 1))
            if self.balance > 0:  # soft Sinkhorn in log space (module docstring)
                log_target = math.log((self.balance_cap or 1.0) * n / self.n_clusters)
                for _ in range(self.balance_iters):
                    log_membership = log_membership.log_softmax(-1)  # rows
                    log_size = log_membership.logsumexp(1, keepdim=True)  # [b, 1, R] log m_A
                    step = log_target - log_size
                    if self.balance_cap is not None:
                        step = step.clamp(max=0)  # only trim clusters above the cap
                    log_membership = log_membership + self.balance * step  # columns
            return log_membership.softmax(-1)

    def pool(self, h, e, S, inputs) -> tuple[torch.Tensor, torch.Tensor]:
        """-> cluster tokens s [b, R, token_dim], cluster pairs z [b, R, R, pair_dim]. Sums in >= fp32."""
        idx = inputs["edge_idx"]
        dtype = S.dtype
        b, n, _ = idx.shape
        mean_size = n / self.n_clusters
        h_proj, e_proj = self.pool_s(h).to(dtype), self.pool_e(e).to(dtype)  # projections still under autocast
        with torch.autocast("cuda", enabled=False):
            mass = S.sum(1)  # [b, R] (soft) number of points per cluster
            s = torch.einsum("bnA,bnc->bAc", S, h_proj) / mass[..., None]

            S_partner = gather_nodes(S, idx)  # [b, n, k, R]: cluster weights of every edge's partner
            per_point = torch.einsum("bnkB,bnkc->bnBc", S_partner, e_proj)
            z = torch.einsum("bnA,bnBc->bABc", S, per_point) / mean_size
            edge_weight = torch.einsum("bnA,bnkB->bAB", S, S_partner) / mean_size

            positions, geodesic = inputs["positions"].to(dtype), inputs["geodesic"].to(dtype)
            centroids = torch.einsum("bnA,bnd->bAd", S, positions) / mass[..., None]
            diff = centroids[:, :, None] - centroids[:, None, :]
            centroid_dist = (diff.pow(2).sum(-1) + 1e-12).sqrt()  # no cdist: its gradient is NaN at distance 0
            mean_geodesic = S.transpose(1, 2) @ geodesic @ S / (mass[:, :, None] * mass[:, None, :])
            geometry = torch.cat([log_rbf_encoding(centroid_dist), log_rbf_encoding(mean_geodesic)], -1)
        z = z + self.edge_weight(edge_weight[..., None]) + self.embed_geometry(geometry)
        from_a, from_b = self.s_to_z(s).chunk(2, -1)
        z = z + from_a[:, :, None] + from_b[:, None, :]
        return s, z

    @torch.no_grad()
    def diagnostics(self, inputs: dict) -> str:
        """cluster sizes, clusters used, share of clusters straddling distant chain parts; soft: confidence, sigma,
        spread of the learned score (0 = still pure soft Voronoi)"""
        _, e, S = self.encode(inputs)
        labels = S.argmax(2)  # [b, n] hard cluster of every point
        one_hot = F.one_hot(labels, self.n_clusters).float()
        sizes = one_hot.sum(1)  # [b, R]
        same = labels[:, :, None] == labels[:, None, :]
        far = (inputs["geodesic"].float() > STRADDLE_DELTA) & same  # [b, n, n] pairs in one cluster, far on chain
        straddling = (one_hot.transpose(1, 2) @ far.float()).amax(2) > 0  # [b, R] cluster has a far pair
        used = sizes > 0
        line = (
            f"  pool: size min {sizes[used].min():.0f} mean {sizes[used].mean():.1f} max {sizes.max():.0f} "
            f"| used {used.float().sum(1).mean():.1f}/{self.n_clusters} "
            f"| straddling {straddling[used].float().mean() * 100:.1f}%"
        )
        if self.pooling == "seeded_soft":
            line += (
                f" | confidence {S.amax(2).mean():.2f} | sigma {self.log_sigma.exp().item():.4f} "
                f"| score std {self.last_score_std:.3f}"
            )
        if self.pooling == "graph_soft":
            lengths = self.road_lengths(e)  # [b, n, k]
            edge_delta = inputs["geodesic"].float().gather(2, inputs["edge_idx"])  # chain distance of every edge
            same_strand, other_strand = edge_delta < STRADDLE_DELTA / 2, edge_delta > STRADDLE_DELTA
            soft_size_max = S.sum(1).amax(1).mean()  # largest soft cluster (what the pooling uses), batch mean
            entropy = -(S * S.clamp_min(1e-12).log()).sum(2)  # [b, n] entropy of every point's row
            line += (
                f" | confidence {S.amax(2).mean():.2f} | soft size max {soft_size_max:.1f} "
                f"| clusters per point {entropy.exp().mean():.2f} "
                f"| road same strand {lengths[same_strand].mean():.2f} "
                f"/ other strand {lengths[other_strand].mean():.2f} | road std {lengths.std():.3f}"
            )
        return line


def pooling_dtype(x: torch.Tensor) -> torch.dtype:
    """fp64 stays fp64 (invariance check), everything else pools in fp32"""
    return torch.float64 if x.dtype == torch.float64 else torch.float32
