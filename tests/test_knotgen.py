import numpy as np
import pytest
from geometry_mnist.knotgen.braidclosure import generate_braid_closure, resample_normalize_braid_closure

WORDS = [[1], [1, 1, 1], [1, -2, 1, -2], [1, -2, 1, 3, 2, 2, -4, -3, 2, -3, -3, -4]]

def edge_lengths(pts):
    # roll includes the closing edge, so this also checks closure
    return np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)

@pytest.mark.parametrize("word", WORDS, ids=str)
def test_output_shape(word):
    n_strands = max(abs(op) for op in word) + 1
    # each op produces one segment with n_strands elements
    assert generate_braid_closure(word, n_pts_per_ops=30).shape == (len(word) * n_strands * 30, 3)

@pytest.mark.parametrize("word", [[], [0], [1, 0, 1, 1]], ids=str)
def test_degenerate_words(word):
    with pytest.raises(ValueError, match="invalid word"):
        generate_braid_closure(word)

@pytest.mark.parametrize("word", WORDS, ids=str)
def test_no_jumps(word):
    e = edge_lengths(generate_braid_closure(word))
    assert e.max() < 5 * np.median(e)

@pytest.mark.parametrize("word", [[1, 1], [2, 2, 2], [1, 1, 1, 3]], ids=str)
def test_links_are_rejected(word):
    with pytest.raises(ValueError, match="disjoint"):
        generate_braid_closure(word)

@pytest.mark.parametrize("word", WORDS, ids=str)
def test_resample_normalizes(word):
    pts = resample_normalize_braid_closure(generate_braid_closure(word), n_resample=512)
    e = edge_lengths(pts)
    assert pts.shape == (512, 3)
    assert e.sum() == pytest.approx(1)
    np.testing.assert_allclose(pts.mean(axis=0), 0, atol=1e-12)
    assert e.std() / e.mean() < 0.01

def test_resample_ignores_scale_and_shift():
    pts = generate_braid_closure([1, 1, 1])
    np.testing.assert_allclose(
        resample_normalize_braid_closure(pts * 7 + [1, 2, 3], 256),
        resample_normalize_braid_closure(pts, 256), atol=1e-9)