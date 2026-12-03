""" diagnostics for testing the knot scrambler: crossing detection via writhe, kink/separation stats, shape decorrelation """

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from geometry_mnist.knotscramble.chain import _arc_length_resample_batched, _calc_total_ropelength_batched
from geometry_mnist.knotscramble.energy import _calc_cos_phi_batched, _calc_distances_squared_batched


# ===== loading ================================================================

def load_normalized_knot(path, n_pts: int) -> torch.Tensor:
    """ loads a relaxed knot [n, 3], resamples it to n_pts, centers it and scales it to unit ropelength """

    pts = torch.as_tensor(np.load(path))[None, :, :] # singleton batch dim
    pts = _arc_length_resample_batched(pts, n_resample=n_pts)
    pts -= pts.mean(dim=1, keepdim=True)
    pts /= _calc_total_ropelength_batched(pts)[:, None, None]
    return pts[0]


# ===== quality stats ==========================================================

def max_turning_angle_deg(pts_batch: torch.Tensor) -> torch.Tensor:
    """ sharpest angle between successive links per chain [b, ] in degrees """

    cos_phi = _calc_cos_phi_batched(pts_batch).amin(dim=1)
    return torch.rad2deg(torch.acos(cos_phi.clamp(-1, 1)))

def min_strandsep(pts_batch: torch.Tensor, far_pairs_mask: torch.Tensor) -> torch.Tensor:
    """ smallest distance between points that are far apart along the chain [b, ] """

    dst = _calc_distances_squared_batched(pts_batch)
    return dst[:, far_pairs_mask].amin(dim=1).sqrt()


# ===== writhe (crossing detection) ============================================

def _writhe_pair_matrix(p: torch.Tensor) -> torch.Tensor:
    """ exact (Klenin & Langowski) writhe contribution of every segment pair [b, n, n] of closed polygons [b, n, 3], fp64 """

    p = p.double()
    n = p.shape[1]
    q = p.roll(-1, dims=1)                                   # segment i: p_i -> q_i
    p1, p2 = p[:, :, None], q[:, :, None]                    # segment i  [b, n, 1, 3]
    p3, p4 = p[:, None, :], q[:, None, :]                    # segment j  [b, 1, n, 3]
    r13, r14, r23, r24 = p3 - p1, p4 - p1, p3 - p2, p4 - p2  # [b, n, n, 3]
    nrm = lambda v: v / v.norm(dim=-1, keepdim=True)
    n1, n2 = nrm(torch.cross(r13, r14, dim=-1)), nrm(torch.cross(r14, r24, dim=-1))
    n3, n4 = nrm(torch.cross(r24, r23, dim=-1)), nrm(torch.cross(r23, r13, dim=-1))
    asn = lambda a, b: torch.asin((a * b).sum(-1).clamp(-1, 1))
    omega = asn(n1, n2) + asn(n2, n3) + asn(n3, n4) + asn(n4, n1)  # [b, n, n]
    del n1, n2, n3, n4, r14, r23, r24
    r12, r34 = (q - p)[:, :, None], (q - p)[:, None, :]
    sign = torch.sign((torch.cross(r34.expand_as(r13), r12.expand_as(r13), dim=-1) * r13).sum(-1))
    idx = torch.arange(n, device=p.device)
    d = (idx[:, None] - idx[None]).abs()
    valid = torch.minimum(d, n - d) > 1                      # skip self + adjacent segments
    return torch.where(valid, torch.nan_to_num(omega * sign), 0.0) / (4 * math.pi)

def writhe_batched(pts_batch: torch.Tensor, chunk: int = 2) -> torch.Tensor:
    """ exact writhe per chain [b, ]. changes smoothly under deformation, except for a jump of +-2 when two strands pass through each other. chunked over the batch to bound memory (n=1024 needs ~0.5GB per chain) """

    return torch.cat([_writhe_pair_matrix(p).sum(dim=(1, 2)) for p in pts_batch.split(chunk)])

def locate_writhe_jump(before: torch.Tensor, after: torch.Tensor) -> tuple[int, int, int, float]:
    """ for one chain [n, 3]: segment pair whose writhe contribution changed most -> (i, j, arc distance in points, change). a small arc distance means a local curl flipped, a large one a real strand passage """

    D = (_writhe_pair_matrix(after[None]) - _writhe_pair_matrix(before[None]))[0]
    D = D + D.T # ordered pairs (i, j) and (j, i) together
    n = D.shape[0]
    i, j = divmod(int(D.abs().argmax()), n)
    return i, j, min(abs(i - j), n - abs(i - j)), D[i, j].item()


@dataclass
class WritheTracker:
    """ callback for mixstep / simstep: measures the writhe change of every update and resample, logs jumps |dWr| > threshold """

    far_pairs_mask: torch.Tensor
    track_mix: bool = False # mix is a smooth flow and the most expensive part to track
    threshold: float = 1.0
    dwr: dict = field(default_factory=dict)    # phase -> list of |dWr| arrays
    jumps: list = field(default_factory=list)  # dicts, one per detected jump
    step: int = 0                              # set from outside to label the compound step

    def __call__(self, ev) -> None:
        if ev.phase.startswith("mix") and not self.track_mix:
            return
        dw = (writhe_batched(ev.pts_after) - writhe_batched(ev.pts_before)).cpu()
        self.dwr.setdefault(ev.phase, []).append(dw.abs().numpy())
        for k in (dw.abs() > self.threshold).nonzero().flatten().tolist():
            i, j, arc, pair_dw = locate_writhe_jump(ev.pts_before[k], ev.pts_after[k])
            self.jumps.append(dict(
                step=self.step, phase=ev.phase, iteration=ev.iteration, chain=int(ev.idx[k]), dWr=dw[k].item(),
                minsep_before=min_strandsep(ev.pts_before[k:k+1], self.far_pairs_mask).item(),
                pair=(i, j), arc_pts=arc, pair_dWr=pair_dw,
            ))

    def summary(self) -> dict:
        return {ph: np.concatenate(v) for ph, v in self.dwr.items()}


# ===== shape decorrelation ====================================================

def shape_corr(
    pts_a: torch.Tensor, pts_b: torch.Tensor,
    stride: int = 8, min_arc_frac: float = 0.1, max_shift: int = 64, shift_step: int = 2,
) -> torch.Tensor:
    """ shape similarity per chain pair [b, ] of two batches [b, n, 3]. fingerprint = distances between every stride-th point, only for pairs >= min_arc_frac of the chain apart (close pairs are always similar). rotation/translation invariant. the resampler slowly drifts the index origin, so the pearson correlation is maximised over cyclic index shifts of +-max_shift points """

    n = pts_a.shape[1]
    m = n // stride
    i = torch.arange(m, device=pts_a.device)
    arc = (i[:, None] - i[None]).abs()
    arc = torch.minimum(arc, m - arc)
    pairs = torch.triu(arc >= max(1, int(min_arc_frac * m)), diagonal=1)

    def fingerprint(p, shift):
        q = p[:, (i * stride + shift) % n].double()
        f = torch.cdist(q, q)[:, pairs]
        f = f - f.mean(dim=1, keepdim=True)
        return f / f.norm(dim=1, keepdim=True)

    fa = fingerprint(pts_a, 0)
    shifts = range(-max_shift, max_shift + 1, shift_step)
    return torch.stack([(fa * fingerprint(pts_b, s)).sum(dim=1) for s in shifts]).amax(dim=0)
