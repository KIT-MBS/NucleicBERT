"""TDD tests for comparison.py (spearman_r, topk_overlap).

Also verifies the public exports (both functions must be
importable from `nucleicbert.coevolution`).
"""
import numpy as np
import pytest


def test_exports():
    """spearman_r and topk_overlap importable from nucleicbert.coevolution."""
    from nucleicbert.coevolution import spearman_r, topk_overlap  # noqa: F401
    assert callable(spearman_r)
    assert callable(topk_overlap)


def test_spearman_r_identical():
    """spearman_r(M, M) == 1.0 for any non-degenerate matrix."""
    from nucleicbert.coevolution import spearman_r
    rng = np.random.default_rng(0)
    M = rng.standard_normal((20, 20)).astype(np.float32)
    assert spearman_r(M, M) == pytest.approx(1.0, abs=1e-6)


def test_spearman_r_value():
    """spearman_r returns a float in [-1, 1] for two different L=20 matrices."""
    from nucleicbert.coevolution import spearman_r
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 20)).astype(np.float32)
    B = rng.standard_normal((20, 20)).astype(np.float32)
    rho = spearman_r(A, B)
    assert isinstance(rho, float)
    assert -1.0 <= rho <= 1.0


def test_spearman_r_shape_mismatch():
    """spearman_r raises ValueError on shape mismatch."""
    from nucleicbert.coevolution import spearman_r
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 20)).astype(np.float32)
    B = rng.standard_normal((15, 15)).astype(np.float32)
    with pytest.raises(ValueError):
        spearman_r(A, B)


def test_spearman_r_tie_aware_average_ranks():
    """exact ties use average ranks rather than first-occurrence order."""
    from nucleicbert.coevolution import spearman_r

    A = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    B = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    assert spearman_r(A, B) == pytest.approx(-0.5, abs=1e-6)


def test_spearman_r_raises_on_nonfinite_upper_triangle():
    """non-finite upper-triangle values must fail loudly."""
    from nucleicbert.coevolution import spearman_r

    A = np.array(
        [
            [0.0, np.nan, 1.0],
            [0.0, 0.0, 2.0],
            [1.0, 2.0, 0.0],
        ],
        dtype=np.float32,
    )
    B = np.ones((3, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="upper triangle contains non-finite"):
        spearman_r(A, B)


def test_topk_overlap_identical():
    """topk_overlap(M, M, k) == 1.0 for any non-degenerate matrix and valid k."""
    from nucleicbert.coevolution import topk_overlap
    rng = np.random.default_rng(0)
    M = rng.standard_normal((20, 20)).astype(np.float32)
    assert topk_overlap(M, M, k=10) == pytest.approx(1.0, abs=1e-6)


def test_topk_overlap_range():
    """topk_overlap returns a float in [0, 1] for two different matrices."""
    from nucleicbert.coevolution import topk_overlap
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 20)).astype(np.float32)
    B = rng.standard_normal((20, 20)).astype(np.float32)
    overlap = topk_overlap(A, B, k=10)
    assert isinstance(overlap, float)
    assert 0.0 <= overlap <= 1.0


def test_topk_overlap_invalid_k():
    """topk_overlap raises ValueError on k<1 or k>n_pairs."""
    from nucleicbert.coevolution import topk_overlap
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 20)).astype(np.float32)
    with pytest.raises(ValueError):
        topk_overlap(A, A, k=0)
    # L=20 -> upper triangle pairs = 20*19/2 = 190. k > 190 must raise.
    with pytest.raises(ValueError):
        topk_overlap(A, A, k=10**6)


def test_topk_overlap_raises_on_nonfinite_upper_triangle():
    """non-finite upper-triangle values must fail loudly."""
    from nucleicbert.coevolution import topk_overlap

    A = np.array(
        [
            [0.0, 1.0, np.inf],
            [1.0, 0.0, 2.0],
            [np.inf, 2.0, 0.0],
        ],
        dtype=np.float32,
    )
    B = np.ones((3, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="upper triangle contains non-finite"):
        topk_overlap(A, B, k=1)


# =============================================================================
# min_sep filter on Spearman / topk_overlap
# =============================================================================


def test_spearman_r_min_sep_default_matches_legacy():
    """min_sep=1 default reproduces pre-fix behaviour exactly."""
    from nucleicbert.coevolution import spearman_r
    rng = np.random.default_rng(7)
    A = rng.standard_normal((30, 30)).astype(np.float32)
    B = rng.standard_normal((30, 30)).astype(np.float32)
    assert spearman_r(A, B, min_sep=1) == pytest.approx(spearman_r(A, B), abs=1e-9)


def test_spearman_r_min_sep_drops_short_range_pairs():
    """min_sep=6 must remove |i-j| in [1, 5] pairs from the rank correlation.

    Build matrices that AGREE on the short-range diagonal band but DISAGREE
    on the long-range pairs. With min_sep=1 the short-range agreement
    inflates rho relative to the pure long-range comparison; with min_sep=6
    only long-range pairs are scored and rho should drop.
    """
    from nucleicbert.coevolution import spearman_r
    rng = np.random.default_rng(11)
    L = 30
    A = rng.standard_normal((L, L)).astype(np.float32)
    A = (A + A.T) / 2.0  # symmetric
    B = -A.copy()
    # Force short-range pairs (|i-j| <= 5) to agree exactly.
    for d in range(1, 6):
        for i in range(L - d):
            j = i + d
            B[i, j] = A[i, j]
            B[j, i] = A[j, i]
    rho_with_short = spearman_r(A, B, min_sep=1)
    rho_long_only = spearman_r(A, B, min_sep=6)
    # min_sep=1 score is inflated by short-range agreement; min_sep=6
    # exposes the long-range disagreement (rho near -1).
    assert rho_long_only < rho_with_short
    assert rho_long_only == pytest.approx(-1.0, abs=1e-6)


def test_spearman_r_min_sep_invalid():
    """min_sep < 1 must raise ValueError."""
    from nucleicbert.coevolution import spearman_r
    A = np.zeros((10, 10), dtype=np.float32)
    A[np.triu_indices(10, k=1)] = np.arange(45)
    B = A.copy()
    with pytest.raises(ValueError, match="min_sep must be >= 1"):
        spearman_r(A, B, min_sep=0)
    with pytest.raises(ValueError, match="min_sep must be >= 1"):
        spearman_r(A, B, min_sep=-3)


def test_topk_overlap_min_sep_filters_pool():
    """topk_overlap with min_sep restricts both candidate pool and ranking."""
    from nucleicbert.coevolution import topk_overlap
    L = 20
    # A and B both rank short-range pairs highest; long-range agree perfectly.
    A = np.zeros((L, L), dtype=np.float32)
    B = np.zeros((L, L), dtype=np.float32)
    for d in range(1, L):
        for i in range(L - d):
            j = i + d
            # Short-range A high, B low; long-range both share rank by index.
            if d <= 3:
                A[i, j] = 100.0 - d * 0.001 - i * 0.0001
                B[i, j] = -100.0 + d * 0.001 + i * 0.0001
            else:
                # share monotone values so they rank identically here
                A[i, j] = i + 0.01 * j
                B[i, j] = i + 0.01 * j
            A[j, i] = A[i, j]
            B[j, i] = B[i, j]
    # With min_sep=1, top-K is dominated by disagreeing short-range pairs.
    overlap_short = topk_overlap(A, B, k=10, min_sep=1)
    # With min_sep=4, short-range pairs are excluded; top-K is the agreeing
    # long-range tail and overlap should be much higher.
    overlap_long = topk_overlap(A, B, k=10, min_sep=4)
    assert overlap_long > overlap_short
    assert overlap_long == pytest.approx(1.0, abs=1e-6)
