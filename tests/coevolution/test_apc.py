"""Tests for apply_apc + apply_distance_apc (apc.py)."""
import numpy as np
import pytest

from nucleicbert.coevolution.apc import apply_apc, apply_distance_apc


def test_apc_zero_global_mean_returns_copy():
    """Degenerate case: all-zero matrix must not produce NaN/inf."""
    M = np.zeros((5, 5), dtype=np.float32)
    result = apply_apc(M)
    assert not np.any(np.isnan(result))
    assert not np.any(np.isinf(result))


def test_apc_constant_matrix_returns_copy():
    """Constant non-zero matrix: APC should produce a finite zero matrix."""
    M = np.ones((4, 4), dtype=np.float32)
    result = apply_apc(M)
    np.testing.assert_allclose(result, np.zeros_like(M), atol=1e-6)


def test_apc_does_not_mutate_input():
    """apply_apc must not mutate the input array."""
    M = np.random.default_rng(0).random((6, 6)).astype(np.float32)
    original = M.copy()
    apply_apc(M)
    np.testing.assert_array_equal(M, original)


def test_apc_output_dtype():
    """Output is always float32 regardless of input dtype."""
    M = np.eye(5, dtype=np.float64)
    result = apply_apc(M)
    assert result.dtype == np.float32


def test_apc_partial_nan_rows_columns_preserved():
    """Partial NaN rows/cols should be ignored in APC means and preserved in output."""
    M = np.array(
        [
            [0.0, 1.0, np.nan],
            [1.0, 0.0, np.nan],
            [np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    result = apply_apc(M)
    expected = np.array(
        [
            [-0.5, 0.5, np.nan],
            [0.5, -0.5, np.nan],
            [np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(
        np.nan_to_num(result, nan=0.0),
        np.nan_to_num(expected, nan=0.0),
        atol=1e-6,
    )
    np.testing.assert_array_equal(np.isnan(result), np.isnan(M))


def test_apc_rejects_non_square():
    """apply_apc should fail loudly on non-square inputs."""
    with pytest.raises(ValueError, match="square matrix"):
        apply_apc(np.ones((2, 3), dtype=np.float32))


def test_apc_symmetry_preserved():
    """APC of a symmetric matrix is symmetric."""
    rng = np.random.default_rng(42)
    raw = rng.random((8, 8)).astype(np.float32)
    M = (raw + raw.T) / 2
    result = apply_apc(M)
    np.testing.assert_allclose(result, result.T, atol=1e-6)


# =============================================================================
# Distance-stratified APC
# =============================================================================


def test_apply_distance_apc_removes_distance_dependent_bias():
    """A matrix that is purely a function of |i-j| reduces to ~0 after dist-APC."""
    L = 30
    M = np.zeros((L, L), dtype=np.float32)
    # Purely distance-dependent decay -- the kind of structure ordinary APC
    # cannot remove from MLM couplings.
    for i in range(L):
        for j in range(L):
            if i != j:
                M[i, j] = 1.0 / abs(i - j)
    out = apply_distance_apc(M)
    # Off-diagonal entries should vanish to machine zero (every band had a
    # constant value, so subtracting the band mean leaves zero).
    iu, ju = np.triu_indices(L, k=1)
    np.testing.assert_allclose(out[iu, ju], 0.0, atol=1e-6)


def test_apply_distance_apc_preserves_non_distance_signal():
    """Distance-APC removes only the distance-dependent component.

    A matrix C[i, j] = f(|i-j|) + g(i, j) with g symmetric and zero-band-mean
    should reduce to g exactly (up to float precision).
    """
    L = 20
    rng = np.random.default_rng(3)
    # Distance-dependent background.
    bg = np.zeros((L, L), dtype=np.float64)
    for d in range(1, L):
        for i in range(L - d):
            bg[i, i + d] = 5.0 / d
            bg[i + d, i] = 5.0 / d
    # Symmetric residual with zero band mean per d.
    g = rng.standard_normal((L, L)).astype(np.float64)
    g = (g + g.T) / 2.0
    np.fill_diagonal(g, 0.0)
    for d in range(1, L):
        i_idx = np.arange(L - d)
        j_idx = i_idx + d
        band_vals = np.concatenate([g[i_idx, j_idx], g[j_idx, i_idx]])
        mu = band_vals.mean()
        g[i_idx, j_idx] -= mu
        g[j_idx, i_idx] -= mu
    M = (bg + g).astype(np.float32)
    out = apply_distance_apc(M)
    np.testing.assert_allclose(out, g.astype(np.float32), atol=1e-5)


def test_apply_distance_apc_does_not_mutate_input():
    """apply_distance_apc must not mutate the input array."""
    rng = np.random.default_rng(13)
    M = rng.standard_normal((10, 10)).astype(np.float32)
    original = M.copy()
    apply_distance_apc(M)
    np.testing.assert_array_equal(M, original)


def test_apply_distance_apc_preserves_nan_mask():
    """Non-finite cells must round-trip unchanged through distance-APC."""
    M = np.zeros((5, 5), dtype=np.float32)
    M[0, 1] = M[1, 0] = np.nan
    M[2, 3] = M[3, 2] = 1.0
    M[1, 4] = M[4, 1] = 2.0
    out = apply_distance_apc(M)
    assert np.isnan(out[0, 1]) and np.isnan(out[1, 0])
    assert not np.isnan(out[2, 3])


def test_apply_distance_apc_output_dtype():
    """Output is float32 regardless of input dtype."""
    M = np.eye(5, dtype=np.float64)
    out = apply_distance_apc(M)
    assert out.dtype == np.float32


def test_apply_distance_apc_rejects_non_square():
    """Non-square inputs must fail loudly."""
    with pytest.raises(ValueError, match="square matrix"):
        apply_distance_apc(np.ones((3, 5), dtype=np.float32))


def test_apply_distance_apc_symmetry_preserved():
    """A symmetric input stays symmetric after distance-APC."""
    rng = np.random.default_rng(99)
    raw = rng.random((12, 12)).astype(np.float32)
    M = (raw + raw.T) / 2
    out = apply_distance_apc(M)
    np.testing.assert_allclose(out, out.T, atol=1e-6)
