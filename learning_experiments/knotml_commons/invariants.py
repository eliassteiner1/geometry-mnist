"""Exact knot invariant: the Alexander polynomial of a closed polygon, from one 2D projection.

Method:
  1. project onto the xy plane and find all crossings (which segment is over / under, crossing sign)
  2. Wirtinger presentation: one generator per arc (piece of the chain between two under-crossings),
     one relation per crossing
  3. Fox derivatives of the relations -> the Alexander matrix, with entries 1 - t, t, -1 (abelianised)
  4. drop one row and one column; the determinant is the Alexander polynomial (up to a factor +-t^k)
The determinant is a polynomial in t. It is computed exactly without polynomial arithmetic: evaluate it at the
integers t = 1 .. m+1 modulo a large prime P, then interpolate. The coefficients are small, so mod P they are exact.

Validation: the results agree exactly with topoly (Sulkowska lab) on the unknot, trefoil, figure-eight, all 10 base
knots and 195 scrambled samples at 1024 and 128 points (2026-12-08). topoly was not kept as a dependency: it is
~3x slower per sample and occasionally takes minutes on strongly tangled chains.
"""

import numpy as np

P = 2_147_483_647  # prime (2^31 - 1); P^2 < 2^63, so products of two residues fit into int64


# ======================================================================================================================
# crossings of a projection
# ======================================================================================================================


def find_crossings(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """crossings of the closed polygon projected onto the xy plane.

    -> over_pos, under_pos: position of the crossing along the chain on the over / under strand,
       as segment index + fraction (so 12.3 = 30% along segment 12); sign: +1 / -1 crossing sign
    """
    n = len(points)
    start = points
    seg = np.roll(points, -1, 0) - points
    bbox_lo = np.minimum(start, start + seg)[:, :2]
    bbox_hi = np.maximum(start, start + seg)[:, :2]

    # candidate pairs: non-adjacent segments whose 2D bounding boxes overlap
    i, j = np.triu_indices(n, k=2)
    not_neighbours = ~((i == 0) & (j == n - 1))  # closed chain: the first and last segment are neighbours
    i, j = i[not_neighbours], j[not_neighbours]
    boxes_overlap = (bbox_lo[i] <= bbox_hi[j]).all(1) & (bbox_lo[j] <= bbox_hi[i]).all(1)
    i, j = i[boxes_overlap], j[boxes_overlap]

    # 2D intersection: start_i + s * seg_i = start_j + u * seg_j, solved with 2x2 determinants (Cramer's rule)
    seg_i, seg_j = seg[i, :2], seg[j, :2]
    gap = start[j, :2] - start[i, :2]
    denom = seg_i[:, 0] * seg_j[:, 1] - seg_i[:, 1] * seg_j[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):  # parallel segments: denom = 0, filtered out below
        s = (gap[:, 0] * seg_j[:, 1] - gap[:, 1] * seg_j[:, 0]) / denom
        u = (gap[:, 0] * seg_i[:, 1] - gap[:, 1] * seg_i[:, 0]) / denom
    hit = (denom != 0) & (s >= 0) & (s < 1) & (u >= 0) & (u < 1)
    i, j, s, u = i[hit], j[hit], s[hit], u[hit]

    # which strand is on top: compare the heights z at the crossing point
    z_i = start[i, 2] + s * seg[i, 2]
    z_j = start[j, 2] + u * seg[j, 2]
    i_is_over = z_i > z_j
    over_pos = np.where(i_is_over, i + s, j + u)
    under_pos = np.where(i_is_over, j + u, i + s)
    over_dir = np.where(i_is_over[:, None], seg[i, :2], seg[j, :2])
    under_dir = np.where(i_is_over[:, None], seg[j, :2], seg[i, :2])
    # crossing sign = orientation of (under direction, over direction) in the plane
    sign = np.sign(under_dir[:, 0] * over_dir[:, 1] - under_dir[:, 1] * over_dir[:, 0]).astype(np.int64)
    return over_pos, under_pos, sign


def alexander_matrix(over_pos, under_pos, sign) -> tuple[np.ndarray, np.ndarray]:
    """Fox matrix M(t) = m0 + t * m1 of the Wirtinger presentation: one row per crossing, one column per arc"""
    n_crossings = len(under_pos)
    order = np.argsort(under_pos)  # crossing k = the k-th under-crossing along the chain
    under_sorted = under_pos[order]
    over_pos, sign = over_pos[order], sign[order]
    # arc k runs from under-crossing k to under-crossing k+1; the over strand belongs to the arc that contains it
    over_arc = (np.searchsorted(under_sorted, over_pos, side="right") - 1) % n_crossings
    m0 = np.zeros((n_crossings, n_crossings), dtype=np.int64)
    m1 = np.zeros((n_crossings, n_crossings), dtype=np.int64)
    for k in range(n_crossings):
        over, arc_in, arc_out = over_arc[k], (k - 1) % n_crossings, k
        m0[k, over] += 1
        m1[k, over] -= 1  # entry 1 - t
        if sign[k] > 0:  # relation x_out = x_over x_in x_over^-1
            m1[k, arc_in] += 1
            m0[k, arc_out] -= 1
        else:  # relation x_out = x_over^-1 x_in x_over   (row multiplied by -t)
            m0[k, arc_in] -= 1
            m1[k, arc_out] += 1
    return m0, m1


# ======================================================================================================================
# exact polynomial determinant
# ======================================================================================================================


def det_mod_p_batched(matrices: np.ndarray) -> np.ndarray:
    """matrices [k, m, m] int64 in [0, P) -> det mod P of each. Gaussian elimination, vectorised over the k matrices.

    Divisions are multiplications with the modular inverse a^(P-2) (Fermat's little theorem).
    """
    matrices = matrices.copy()
    k, m, _ = matrices.shape
    det = np.ones(k, dtype=np.int64)
    batch = np.arange(k)
    for col in range(m):
        # pivot: first row at or below the diagonal with a non-zero entry in this column
        pivot_row = (matrices[:, col:, col] != 0).argmax(1) + col
        swapped = pivot_row != col
        row_col, row_pivot = matrices[batch, col].copy(), matrices[batch, pivot_row].copy()
        matrices[batch, col], matrices[batch, pivot_row] = row_pivot, row_col
        det = np.where(swapped, (P - det) % P, det)  # a row swap flips the sign
        pivot = matrices[:, col, col]
        det = det * pivot % P
        inverse = np.array([pow(int(v), P - 2, P) if v else 0 for v in pivot], dtype=np.int64)
        factors = matrices[:, col + 1 :, col] * inverse[:, None] % P
        below = matrices[:, col + 1 :, col:]
        matrices[:, col + 1 :, col:] = (below - factors[:, :, None] * matrices[:, col : col + 1, col:]) % P
    return det


def interpolate_mod_p(xs: list[int], ys: list[int]) -> list[int]:
    """coefficients (lowest power first) of the polynomial through the points (xs, ys), mod P.

    Newton's divided differences, then expanded into ordinary powers with Horner's scheme.
    """
    n = len(xs)
    newton = list(ys)
    for order in range(1, n):
        for i in range(n - 1, order - 1, -1):
            newton[i] = (newton[i] - newton[i - 1]) * pow(xs[i] - xs[i - order], P - 2, P) % P
    poly = [0] * n
    for i in range(n - 1, -1, -1):  # poly <- poly * (x - xs[i]) + newton[i]
        shifted = [0] * n
        for power in range(n - 1):
            shifted[power + 1] = poly[power]
        for power in range(n):
            shifted[power] = (shifted[power] - xs[i] * poly[power]) % P
        shifted[0] = (shifted[0] + newton[i]) % P
        poly = shifted
    return poly


def normalize_polynomial(coefs: list[int]) -> tuple[int, ...]:
    """remove the +-t^k ambiguity: strip leading / trailing zeros, make the lowest coefficient positive"""
    while coefs and coefs[-1] == 0:
        coefs.pop()
    while coefs and coefs[0] == 0:
        coefs.pop(0)
    if not coefs:
        return (0,)
    if coefs[0] < 0:
        coefs = [-v for v in coefs]
    return tuple(coefs)


def alexander_polynomial(points: np.ndarray) -> tuple[tuple[int, ...], int]:
    """closed polygon [n, 3] -> (normalised coefficient tuple, number of crossings in the xy projection)"""
    over_pos, under_pos, sign = find_crossings(points)
    n_crossings = len(under_pos)
    if n_crossings < 3:  # fewer than 3 crossings: always the unknot
        return (1,), n_crossings
    m0, m1 = alexander_matrix(over_pos, under_pos, sign)
    m0, m1 = m0[:-1, :-1], m1[:-1, :-1]  # drop one row and one column
    size = n_crossings - 1  # the determinant has degree <= size, so size + 1 sample points determine it
    ts = list(range(1, size + 2))
    t_values = np.array(ts, dtype=np.int64)[:, None, None]
    matrices = (m0[None] % P + t_values * (m1[None] % P)) % P
    dets = det_mod_p_batched(matrices)
    coefs = interpolate_mod_p(ts, [int(v) for v in dets])
    coefs = [v if v <= P // 2 else v - P for v in coefs]  # residues above P/2 are negative coefficients
    return normalize_polynomial(coefs), n_crossings


def random_rotation_np(rng: np.random.Generator) -> np.ndarray:
    """uniformly random 3x3 rotation or reflection (numpy), for random projection directions"""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    return q * np.sign(np.diag(r))  # sign fix makes Q uniformly distributed


def poly_str(coefs: tuple[int, ...]) -> str:
    """(1, -3, 1) -> '[+1 -3 +1]'"""
    return "[" + " ".join(f"{v:+d}" for v in coefs) + "]"
