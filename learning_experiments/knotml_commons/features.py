"""Input feature sets. Each takes the prepared chain x [b, n, 3] and returns a dict of named network inputs:

  tokens        [b, n, d]      one vector per point
  pairs         [b, n, n, d]   one vector per ordered point pair
  pair_image    [b, c, n, n]   pair channels as an image (CNN)
  edges         [b, n, k, d]   one vector per kNN edge i -> edge_idx[i, m]
  edge_idx      [b, n, k]      partner indices of the edges
  region_pairs  [b, R, R, d]   one vector per pair of chain regions (R regions of n/R consecutive points)
  points        [b, n, 3]      raw coordinates (point cloud networks)

FEATURE_SETS maps a name to the function; feature_dims() reads the shapes off a dummy chain, so networks are built
from those shapes and never hard-code input sizes. Extra options (k, n_regions, random_edges) are keyword arguments.

Which set assumes what:
  angles, angles_xyz        chain order (neighbours along the chain); xyz is rotation-augmented, not invariant
  distance_rows             chain order (rows ordered by chain offset)
  gauss_pairs, gauss_image  chain order + the handcrafted crossing quantity (Gauss term)
  raw_pairs                 chain order (segment vectors, cyclic offset); raw vectors, no invariants
  raw_pairs_unordered       nothing: positions and pair geometry only
  dense_invariant           chain order + rotation invariants incl. the triple product (crossing sign) for every pair
  knn_regions(_raw)         as dense_invariant (raw_pairs) on kNN edges + regions of consecutive chain points
  canonical                 stage 04 standard set: kNN edges with log-RBF of d and of the geodesic distance delta
                            (chain order), oriented-tangent cosines + triple product (switchable: rungs A / B / C)
  pointcloud               nothing: raw xyz / scale

Notation: s_i = x_{i+1} - x_i is the segment leaving point i, u_i = s_i / |s_i| its direction.
"""

import math

import torch
import torch.nn.functional as F

POS_SCALE = 0.03  # ~ knot radius (radius of gyration ~ 0.024); positions are divided by it
SEG_SCALE = 0.008  # segment length at 128 points
N_RBF = 8  # number of Gaussian bumps that encode a distance
RBF_MAX = 0.08  # largest bump centre, raw units (tube diameter 0.01)
N_OFFSET_FREQ = 4  # sin/cos frequencies of the cyclic chain offset
LOG_RBF_RANGE = (0.005, 0.5)  # canonical set: half the tube diameter .. largest geodesic distance (half the chain)
N_LOG_RBF = 16  # canonical set: bumps per distance, neighbouring centres differ by a factor ~1.36
DIST_ROW_SCALES = (0.01, 0.025, 0.06)  # tube diameter, ~ radius of gyration, ~ knot size


# ======================================================================================================================
# small helpers
# ======================================================================================================================


def unit_vectors(v: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """v / |v| along the last dim; a zero vector stays zero"""
    return v / (v.norm(dim=-1, keepdim=True) + eps)


def unit_vectors_clamped(v: torch.Tensor) -> torch.Tensor:
    """v / max(|v|, 1e-12); the variant used by the Gauss term"""
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """scalar product along the last dim"""
    return (a * b).sum(-1)


def segments(x: torch.Tensor) -> torch.Tensor:
    """s_i = x_{i+1} - x_i of the closed chain x [b, n, 3]"""
    return x.roll(-1, 1) - x


def cyclic_offsets(n: int, device) -> torch.Tensor:
    """[n, n] chain offset (j - i) mod n from point i to point j"""
    idx = torch.arange(n, device=device)
    return (idx[None, :] - idx[:, None]) % n


def offset_encoding(offset: torch.Tensor, period: int) -> torch.Tensor:
    """cyclic chain offset -> [..., 2 * N_OFFSET_FREQ] sin/cos of integer frequencies.

    Integer frequencies make the encoding exactly periodic, so offset n - 1 and offset -1 look the same.
    """
    angle = 2 * math.pi * offset[..., None] * torch.arange(1, N_OFFSET_FREQ + 1, device=offset.device) / period
    return torch.cat([angle.sin(), angle.cos()], -1)


def rbf_encoding(dist: torch.Tensor) -> torch.Tensor:
    """[..., 1] distance -> [..., N_RBF] Gaussian bumps with centres from 0 to RBF_MAX (a soft one-hot histogram)"""
    centers = torch.linspace(0, RBF_MAX, N_RBF, device=dist.device, dtype=dist.dtype)
    width = RBF_MAX / (N_RBF - 1)  # = centre spacing
    return torch.exp(-(((dist - centers) / width) ** 2))


def log_rbf_encoding(dist: torch.Tensor) -> torch.Tensor:
    """[...] distance -> [..., N_LOG_RBF] Gaussian bumps in ln(dist), centres log-spaced over LOG_RBF_RANGE.

    phi_k(d) = exp(-((ln d - ln c_k) / w)^2), w = centre spacing in ln units. Relative differences count: 0.01 vs
    0.02 is touching vs not, 0.08 vs 0.09 hardly matters. Distances below 1e-4 are clamped (ln 0 = -inf).
    """
    lo, hi = math.log(LOG_RBF_RANGE[0]), math.log(LOG_RBF_RANGE[1])
    log_centers = torch.linspace(lo, hi, N_LOG_RBF, device=dist.device, dtype=dist.dtype)
    width = (hi - lo) / (N_LOG_RBF - 1)
    return torch.exp(-(((dist.clamp_min(1e-4).log()[..., None] - log_centers) / width) ** 2))


# ======================================================================================================================
# Gauss map (stage 01)
# ======================================================================================================================


def gauss_pair_matrix(x: torch.Tensor) -> torch.Tensor:
    """exact writhe contribution of every segment pair of the closed polygon x [b, n, 3] -> [b, n, n], fp32.

    Klenin & Langowski (2000): the Gauss integral over two straight segments = the solid angle Omega under which
    one segment sees the other, divided by 4 pi, with the sign of the crossing. The same formula as
    geometry_mnist.diagnostics.writhe, lean for on-the-fly use.
    Sum over all pairs = writhe, sum of |.| = average crossing number. Rotation invariant, flips sign under a mirror.
    """
    # segment i runs from p1 to p2 (rows), segment j from p3 to p4 (columns)
    p1, p2 = x[:, :, None], x.roll(-1, 1)[:, :, None]
    p3, p4 = x[:, None, :], x.roll(-1, 1)[:, None, :]
    r13, r14, r23, r24 = p3 - p1, p4 - p1, p3 - p2, p4 - p2
    # normals of the four faces of the tetrahedron spanned by both segments
    n1 = unit_vectors_clamped(torch.cross(r13, r14, dim=-1))
    n2 = unit_vectors_clamped(torch.cross(r14, r24, dim=-1))
    n3 = unit_vectors_clamped(torch.cross(r24, r23, dim=-1))
    n4 = unit_vectors_clamped(torch.cross(r23, r13, dim=-1))

    def asin_dot(a, b):
        return torch.asin(dot(a, b).clamp(-1, 1))

    solid_angle = asin_dot(n1, n2) + asin_dot(n2, n3) + asin_dot(n3, n4) + asin_dot(n4, n1)
    seg = segments(x)
    seg_j, seg_i = seg[:, None, :].expand_as(r13), seg[:, :, None].expand_as(r13)
    crossing_sign = torch.sign(dot(torch.cross(seg_j, seg_i, dim=-1), r13))
    # a segment and its direct neighbours share a point: no crossing possible, the formula is 0/0 there
    n = x.shape[1]
    idx = torch.arange(n, device=x.device)
    index_gap = (idx[:, None] - idx[None]).abs()
    non_adjacent = torch.minimum(index_gap, n - index_gap) > 1
    return torch.where(non_adjacent, torch.nan_to_num(solid_angle * crossing_sign) / (4 * math.pi), 0.0)


def gauss_channels(x: torch.Tensor) -> torch.Tensor:
    """[b, n, 3] -> [b, 4, n, n] rotation invariant pair channels (chirality kept in the Gauss channel)"""
    gauss = gauss_pair_matrix(x)
    midpoints = 0.5 * (x + x.roll(-1, 1))
    dist = torch.cdist(midpoints, midpoints)
    return torch.stack(
        [
            torch.asinh(gauss / 1e-3),  # signed crossing strength, log-compressed
            torch.exp(-dist / 0.02),  # close contacts (tube diameter 0.01)
            torch.exp(-dist / 0.08),  # mid range
            dist / 0.1,  # raw distance
        ],
        dim=1,
    )


# ======================================================================================================================
# token features along the chain
# ======================================================================================================================


def chain_angles(x: torch.Tensor, scales=(1, 2, 4)) -> torch.Tensor:
    """[b, n, 3] closed chain -> [b, n, 3 * len(scales)]: cos of the bend angle, sin/cos of the dihedral angle.

    At scale s the angles are measured between the chords x_{i-s} -> x_i -> x_{i+s} -> x_{i+2s}.
    """
    features = []
    for s in scales:
        prev, nxt, nxt2 = x.roll(s, 1), x.roll(-s, 1), x.roll(-2 * s, 1)
        chord1, chord2, chord3 = x - prev, nxt - x, nxt2 - nxt
        cos_bend = F.cosine_similarity(chord1, chord2, dim=-1)
        normal1, normal2 = torch.cross(chord1, chord2, dim=-1), torch.cross(chord2, chord3, dim=-1)
        # signed dihedral angle between the two planes, via atan2(sin, cos) (standard protein-backbone formula)
        m1 = torch.cross(normal1, F.normalize(chord2, dim=-1), dim=-1)
        dihedral = torch.atan2(dot(m1, normal2), dot(normal1, normal2))
        features += [cos_bend, torch.sin(dihedral), torch.cos(dihedral)]
    return torch.stack(features, -1)


def distance_rows(x: torch.Tensor) -> torch.Tensor:
    """[b, n, 3] -> [b, n, 3 * (n-1)]: row i = distances from x_i to x_{i+1}, ..., x_{i+n-1} (chain order),
    each encoded as exp(-d / scale) at the 3 DIST_ROW_SCALES"""
    b, n, _ = x.shape
    dist = torch.cdist(x, x)  # [b, n, n]
    idx = torch.arange(n, device=x.device)
    offsets = torch.arange(1, n, device=x.device)
    partner = (idx[:, None] + offsets[None]) % n  # [n, n-1], partner[i, k-1] = i + k
    rows = torch.gather(dist, 2, partner[None].expand(b, -1, -1))  # [b, n, n-1]
    return torch.cat([torch.exp(-rows / scale) for scale in DIST_ROW_SCALES], -1)


def raw_tokens(x: torch.Tensor) -> torch.Tensor:
    """[b, n, 9]: position and the two segment vectors at the point"""
    seg_out, seg_in = x.roll(-1, 1) - x, x - x.roll(1, 1)
    return torch.cat([x / POS_SCALE, seg_out / SEG_SCALE, seg_in / SEG_SCALE], -1)


def invariant_tokens(x: torch.Tensor) -> torch.Tensor:
    """[b, n, 5]: |s_{i-1}|, |s_i| (relative to the mean segment length), cos bend, cos/sin torsion"""
    seg = segments(x)
    seg_prev, seg_next = seg.roll(1, 1), seg.roll(-1, 1)
    seg_len = seg.norm(dim=-1, keepdim=True)
    mean_len = seg_len.mean(1, keepdim=True)
    u, u_prev, u_next = unit_vectors(seg), unit_vectors(seg_prev), unit_vectors(seg_next)
    cos_bend = (u_prev * u).sum(-1, keepdim=True)
    normal1 = unit_vectors(torch.cross(u_prev, u, dim=-1))
    normal2 = unit_vectors(torch.cross(u, u_next, dim=-1))
    cos_torsion = (normal1 * normal2).sum(-1, keepdim=True)
    sin_torsion = (torch.cross(normal1, normal2, dim=-1) * u).sum(-1, keepdim=True)
    return torch.cat(
        [seg_len.roll(1, 1) / mean_len - 1, seg_len / mean_len - 1, cos_bend, cos_torsion, sin_torsion], -1
    )


# ======================================================================================================================
# pair features
# ======================================================================================================================


def raw_pair_geometry(x: torch.Tensor, with_offset: bool = True) -> torch.Tensor:
    """[b, n, n, 20]: x_j - x_i, its length, 8 RBF bumps of the length (width 0.01), cyclic offset (j - i).

    Note: the bump width 0.01 is narrower than rbf_encoding's (as in the logged stage03_ver01 runs).
    """
    b, n, _ = x.shape
    rel = x[:, None, :, :] - x[:, :, None, :]  # [b, i, j, 3] = x_j - x_i
    dist = rel.norm(dim=-1, keepdim=True)
    centers = torch.linspace(0, 0.08, N_RBF, device=x.device)
    bumps = torch.exp(-(((dist - centers) / 0.01) ** 2))
    if not with_offset:
        return torch.cat([rel / POS_SCALE, dist / POS_SCALE, bumps], -1)  # [b, n, n, 12]
    offset = offset_encoding(cyclic_offsets(n, x.device), n).expand(b, -1, -1, -1)
    return torch.cat([rel / POS_SCALE, dist / POS_SCALE, bumps, offset], -1)


def pair_invariants(p_i, u_i, p_j, u_j, offset, period: int) -> torch.Tensor:
    """[..., 21] rotation invariants of a pair of oriented points (p_i, u_i), (p_j, u_j) + their cyclic offset.

    distance |r| (r = p_j - p_i), 8 RBF bumps, cos(r, u_i), cos(r, u_j), cos(u_i, u_j),
    triple product r . (u_i x u_j): the crossing sign, flips under a mirror. All arguments broadcast to [..., 3].
    """
    r = p_j - p_i
    dist = r.norm(dim=-1, keepdim=True)
    r_unit = unit_vectors(r)
    u_i, u_j = torch.broadcast_tensors(u_i, u_j)
    angles = torch.stack(
        [dot(r_unit, u_i), dot(r_unit, u_j), dot(u_i, u_j), dot(r_unit, torch.cross(u_i, u_j, dim=-1))], -1
    )
    offset_enc = offset_encoding(offset, period).to(r.dtype).expand(*dist.shape[:-1], -1)
    return torch.cat([dist / POS_SCALE, rbf_encoding(dist), angles, offset_enc], -1)


def raw_pair_features(p_i, p_j, offset, period: int) -> torch.Tensor:
    """[..., 20] relative vector, its length, RBF bumps of the length, cyclic offset. Arguments broadcast."""
    r = p_j - p_i
    dist = r.norm(dim=-1, keepdim=True)
    offset_enc = offset_encoding(offset, period).to(r.dtype).expand(*dist.shape[:-1], -1)
    return torch.cat([r / POS_SCALE, dist / POS_SCALE, rbf_encoding(dist), offset_enc], -1)


def dense_invariant_pairs(x: torch.Tensor) -> torch.Tensor:
    """[b, n, n, 21] pair_invariants of every point pair, u = direction of the segment leaving the point.

    Written out instead of calling pair_invariants: the concatenation order is the one of the logged runs.
    """
    b, n, _ = x.shape
    r = x[:, None, :, :] - x[:, :, None, :]  # [b, i, j, 3] = x_j - x_i
    dist = r.norm(dim=-1, keepdim=True)
    u = unit_vectors(segments(x))
    u_i, u_j = u[:, :, None, :].expand(-1, -1, n, -1), u[:, None, :, :].expand(-1, n, -1, -1)
    r_unit = unit_vectors(r)  # zero on the diagonal
    angles = torch.stack(
        [dot(r_unit, u_i), dot(r_unit, u_j), dot(u_i, u_j), dot(r_unit, torch.cross(u_i, u_j, dim=-1))], -1
    )
    offset_enc = offset_encoding(cyclic_offsets(n, x.device), n).to(x.dtype).expand(b, -1, -1, -1)
    return torch.cat([dist / POS_SCALE, rbf_encoding(dist), angles, offset_enc], -1)


# ======================================================================================================================
# kNN edges and chain regions (stage03_ver03)
# ======================================================================================================================


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """[b, n, k] indices of the k nearest other points in 3D"""
    dist = torch.cdist(x, x)
    dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))  # a point is not its own neighbour
    return dist.topk(k, dim=-1, largest=False).indices


def random_partners(x: torch.Tensor, k: int) -> torch.Tensor:
    """ablation: [b, n, k] k distinct random other points per point (as many edges as kNN, no spatial selection)"""
    b, n, _ = x.shape
    scores = torch.rand(b, n, n, device=x.device)
    scores.diagonal(dim1=1, dim2=2).fill_(-1.0)  # never pick the point itself
    return scores.topk(k, dim=-1).indices


def gather_nodes(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """per-point features h [b, n, c] at the partner indices idx [b, n, k] -> [b, n, k, c]"""
    b, n, k = idx.shape
    return h.gather(1, idx.reshape(b, n * k, 1).expand(-1, -1, h.shape[-1])).view(b, n, k, -1)


def edge_offsets(idx: torch.Tensor) -> torch.Tensor:
    """[b, n, k] chain offset (j - i) mod n of every edge i -> j = idx[i, m]"""
    n = idx.shape[1]
    return (idx - torch.arange(n, device=idx.device)[None, :, None]) % n


def invariant_edges(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """[b, n, k, 21] pair_invariants of every edge i -> idx[i, m]"""
    u = unit_vectors(segments(x))
    return pair_invariants(
        x[:, :, None], u[:, :, None], gather_nodes(x, idx), gather_nodes(u, idx), edge_offsets(idx), x.shape[1]
    )


def raw_edges(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """[b, n, k, 20] raw_pair_features of every edge"""
    return raw_pair_features(x[:, :, None], gather_nodes(x, idx), edge_offsets(idx), x.shape[1])


def invariant_region_pairs(x: torch.Tensor, n_regions: int) -> torch.Tensor:
    """[b, R, R, 21] pair_invariants of the region centres, with the region direction (its first -> last point)"""
    b, n, _ = x.shape
    regions = x.view(b, n_regions, n // n_regions, 3)
    centres = regions.mean(2)
    directions = unit_vectors(regions[:, :, -1] - regions[:, :, 0])
    offsets = cyclic_offsets(n_regions, x.device)
    return pair_invariants(
        centres[:, :, None], directions[:, :, None], centres[:, None, :], directions[:, None, :], offsets, n_regions
    )


def raw_region_pairs(x: torch.Tensor, n_regions: int) -> torch.Tensor:
    """[b, R, R, 20] raw_pair_features of the region centres"""
    b, n, _ = x.shape
    centres = x.view(b, n_regions, n // n_regions, 3).mean(2)
    offsets = cyclic_offsets(n_regions, x.device)
    return raw_pair_features(centres[:, :, None], centres[:, None, :], offsets, n_regions)


# ======================================================================================================================
# feature sets
# ======================================================================================================================


def angles(x):
    """tokens: bend / dihedral angles at 3 scales"""
    return {"tokens": chain_angles(x)}


def angles_xyz(x):
    """tokens: angles + xyz divided by the mean distance from the origin (not rotation invariant)"""
    xyz = x / x.norm(dim=-1).mean((1,), keepdim=True)[..., None]
    return {"tokens": torch.cat([chain_angles(x), xyz], -1)}


def distance_row_tokens(x):
    """tokens: the distances to all other points, in chain order"""
    return {"tokens": distance_rows(x)}


def gauss_pairs(x):
    """tokens: angles; pairs: the 4 Gauss-map channels"""
    return {"tokens": chain_angles(x), "pairs": gauss_channels(x).permute(0, 2, 3, 1)}


def gauss_image(x):
    """the 4 Gauss-map channels as an image"""
    return {"pair_image": gauss_channels(x)}


def raw_pairs(x):
    """tokens: position + segment vectors; pairs: raw relative geometry + cyclic offset"""
    return {"tokens": raw_tokens(x), "pairs": raw_pair_geometry(x)}


def raw_pairs_unordered(x):
    """tokens: position only; pairs: raw relative geometry without the chain offset"""
    return {"tokens": x / POS_SCALE, "pairs": raw_pair_geometry(x, with_offset=False)}


def dense_invariant(x):
    """tokens: segment lengths + angles; pairs: rotation invariants of every point pair"""
    return {"tokens": invariant_tokens(x), "pairs": dense_invariant_pairs(x)}


def knn_regions(x, k: int = 16, n_regions: int = 32, random_edges: bool = False):
    """tokens + invariant features on the k nearest neighbours of every point + on all pairs of chain regions"""
    idx = random_partners(x, k) if random_edges else knn(x, k)
    return {
        "tokens": invariant_tokens(x),
        "edges": invariant_edges(x, idx),
        "edge_idx": idx,
        "region_pairs": invariant_region_pairs(x, n_regions),
    }


def knn_regions_raw(x, k: int = 16, n_regions: int = 32, random_edges: bool = False):
    """as knn_regions, with raw instead of invariant features"""
    idx = random_partners(x, k) if random_edges else knn(x, k)
    return {
        "tokens": raw_tokens(x),
        "edges": raw_edges(x, idx),
        "edge_idx": idx,
        "region_pairs": raw_region_pairs(x, n_regions),
    }


def chain_tangents(x: torch.Tensor) -> torch.Tensor:
    """[b, n, 3] unit tangent t_i = (x_{i+1} - x_{i-1}) / |...|, the direction the chain runs through point i"""
    return unit_vectors(x.roll(-1, 1) - x.roll(1, 1))


def geodesic_distances(n: int, device, dtype=torch.float32) -> torch.Tensor:
    """[n, n] delta_ij = min(|i - j|, n - |i - j|) / n: shortest way from i to j along the closed chain (length 1).
    Same for every sample: it only carries information through the pairs it is attached to."""
    idx = torch.arange(n, device=device)
    gap = (idx[:, None] - idx[None]).abs()
    return (torch.minimum(gap, n - gap) / n).to(dtype)


def canonical(x, k: int = 16, tangents: bool = True, triple: bool = True):
    """stage 04 standard inputs. All geometry on the k nearest neighbour edges i -> j, rotation invariant:

      log-RBF(d_ij), log-RBF(delta_ij)                  always (delta = chain order, global)
      t_i.t_j, t_i.r_ij, t_j.r_ij (r = unit vector i->j)  tangents=True (oriented tangents = chain order, local)
      r_ij . (t_i x t_j)                                  triple=True (crossing sign; flips under a mirror)
    rung A: everything, rung B: triple=False, rung C: tangents=False (d + delta only).
    No token features (the network starts from one learned vector). positions and geodesic are for the pooling
    only: networks use positions through distances, so the inputs stay invariant.
    """
    b, n, _ = x.shape
    idx = knn(x, k)
    geodesic = geodesic_distances(n, x.device, x.dtype).expand(b, -1, -1)
    r = gather_nodes(x, idx) - x[:, :, None]  # [b, n, k, 3]
    parts = [log_rbf_encoding(r.norm(dim=-1)), log_rbf_encoding(geodesic.gather(2, idx))]
    if tangents:
        t = chain_tangents(x)
        t_i, t_j, r_unit = t[:, :, None].expand_as(r), gather_nodes(t, idx), unit_vectors(r)
        parts.append(torch.stack([dot(t_i, t_j), dot(t_i, r_unit), dot(t_j, r_unit)], -1))
        if triple:
            parts.append(dot(r_unit, torch.cross(t_i, t_j, dim=-1))[..., None])
    return {"edges": torch.cat(parts, -1), "edge_idx": idx, "positions": x, "geodesic": geodesic}


def pointcloud(x, scale: float = 0.05):
    """raw xyz divided by a FIXED scale (~ knot radius, so coordinates are O(1) like unit-sphere ModelNet shapes)"""
    return {"points": x / scale}


FEATURE_SETS = {
    "angles": angles,
    "angles_xyz": angles_xyz,
    "distance_rows": distance_row_tokens,
    "gauss_pairs": gauss_pairs,
    "gauss_image": gauss_image,
    "raw_pairs": raw_pairs,
    "raw_pairs_unordered": raw_pairs_unordered,
    "dense_invariant": dense_invariant,
    "knn_regions": knn_regions,
    "knn_regions_raw": knn_regions_raw,
    "canonical": canonical,
    "pointcloud": pointcloud,
}


def feature_dims(features, n_pts: int) -> dict[str, tuple[int, ...]]:
    """shapes (without the batch dimension) of a feature set's outputs, read off a dummy chain"""
    t = torch.linspace(0, 2 * math.pi, n_pts + 1)[:-1]
    small_loop = torch.stack([t.cos(), t.sin(), 0.1 * (3 * t).sin()], -1)[None] * 0.02
    return {name: tuple(value.shape[1:]) for name, value in features(small_loop).items()}
