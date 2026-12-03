""" exact polygon writhe, used to detect strand crossings

writhe = how much a closed curve coils around itself, summed over all pairs of segments.
it changes smoothly while the curve deforms, but jumps by exactly +-2 when two strands pass through each other.
for polygons it can be computed exactly (Klenin & Langowski 2000): the contribution of a segment pair is the
signed solid angle under which one segment "sees" the other, divided by 4 pi.
"""

import math
from dataclasses import dataclass

import torch


def _unit(vecs: torch.Tensor) -> torch.Tensor:
    """ normalizes vectors along the last dim """

    return vecs / vecs.norm(dim=-1, keepdim=True)

def _asin_of_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """ arcsin of the dot product of two unit-vector tensors along the last dim """

    return torch.asin((a * b).sum(dim=-1).clamp(-1, 1)) # clamp: rounding can push the dot product slightly past +-1 -> nan

def _writhe_pair_matrix(pts_batch: torch.Tensor) -> torch.Tensor:
    """ writhe contribution of every ordered segment pair (i, j) of closed polygons [b, n, 3] -> [b, n, n] """

    pts_batch = pts_batch.double() # fp32 isn't precise enough: a sum over ~1M small terms must resolve jumps of exactly 2
    n_pts = pts_batch.shape[1]
    seg_start = pts_batch
    seg_end = pts_batch.roll(-1, dims=1) # segment k goes from point k to point k+1 (closed chain)

    # broadcast to all pairs: segment i (p1 -> p2) along dim 1, segment j (p3 -> p4) along dim 2
    p1, p2 = seg_start[:, :, None], seg_end[:, :, None] # [b, n, 1, 3]
    p3, p4 = seg_start[:, None, :], seg_end[:, None, :] # [b, 1, n, 3]
    r13, r14, r23, r24 = p3 - p1, p4 - p1, p3 - p2, p4 - p2 # [b, n, n, 3]

    # normals of the 4 faces of the tetrahedron spanned by the two segments
    n1 = _unit(torch.cross(r13, r14, dim=-1))
    n2 = _unit(torch.cross(r14, r24, dim=-1))
    n3 = _unit(torch.cross(r24, r23, dim=-1))
    n4 = _unit(torch.cross(r23, r13, dim=-1))
    solid_angle = _asin_of_dot(n1, n2) + _asin_of_dot(n2, n3) + _asin_of_dot(n3, n4) + _asin_of_dot(n4, n1) # [b, n, n]
    del n1, n2, n3, n4, r14, r23, r24 # each is [b, n, n, 3] in fp64: free them before allocating the next ones

    # sign: whether segment j passes segment i left- or right-handedly
    seg_i_vec = (seg_end - seg_start)[:, :, None].expand_as(r13)
    seg_j_vec = (seg_end - seg_start)[:, None, :].expand_as(r13)
    handedness = torch.sign((torch.cross(seg_j_vec, seg_i_vec, dim=-1) * r13).sum(dim=-1)) # [b, n, n]

    # a segment with itself or its neighbours shares a point -> degenerate tetrahedron (nan), contributes 0 anyway
    seg_idx = torch.arange(n_pts, device=pts_batch.device)
    index_dist = (seg_idx[:, None] - seg_idx[None, :]).abs()
    arc_dist = torch.minimum(index_dist, n_pts - index_dist) # distance along the closed chain
    is_valid_pair = arc_dist > 1

    contribution = torch.nan_to_num(solid_angle * handedness) / (4 * math.pi)
    return torch.where(is_valid_pair, contribution, 0.0)

def writhe_batched(pts_batch: torch.Tensor, chunk_size: int = 2) -> torch.Tensor:
    """ exact writhe per chain -> [b, ] """

    # the pair matrices need ~0.5 GB per chain at n=1024, so only chunk_size chains are processed at once
    return torch.cat([_writhe_pair_matrix(chunk).sum(dim=(1, 2)) for chunk in pts_batch.split(chunk_size)])


@dataclass
class WritheJumpLocation:
    """ the segment pair whose writhe contribution changed most between two states of one chain """

    seg_i: int
    seg_j: int
    arc_dist_pts: int # small: a local curl flipped, large: a real strand passage
    pair_dwr: float # change of this pair's contribution

def locate_writhe_jump(pts_before: torch.Tensor, pts_after: torch.Tensor) -> WritheJumpLocation:
    """ finds where along one chain [n, 3] the writhe changed most between two states """

    pair_dwr = (_writhe_pair_matrix(pts_after[None]) - _writhe_pair_matrix(pts_before[None]))[0] # [n, n]
    pair_dwr = pair_dwr + pair_dwr.T # (i, j) and (j, i) are the same unordered pair, count them together
    n_pts = pair_dwr.shape[0]
    seg_i, seg_j = divmod(int(pair_dwr.abs().argmax()), n_pts) # flat argmax -> row, col
    index_dist = abs(seg_i - seg_j)
    return WritheJumpLocation(seg_i, seg_j, min(index_dist, n_pts - index_dist), pair_dwr[seg_i, seg_j].item())
