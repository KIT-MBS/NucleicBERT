"""Average Product Correction (APC) — shared post-processing for coupling matrices.

Used by both CouplingScorer (MLM-derived couplings) and MSABaselines (MSA-derived
MI matrices). Pure NumPy — no torch dependency, so this module can be imported
from torch-free contexts.
"""
from __future__ import annotations

import numpy as np


def apply_apc(matrix: np.ndarray) -> np.ndarray:
    """Apply Average Product Correction (Dunn/Marks) to any L×L coupling matrix.

    Formula: C_ij_APC = C_ij − (C_i_mean × C_j_mean) / C_total_mean
    Returns a new array; does not mutate input. Non-finite input cells are
    treated as missing values during mean estimation and preserved in-place in
    the returned matrix.

    Args:
        matrix: L×L coupling matrix, any dtype (cast to float32 internally).
    Returns:
        L×L float32 ndarray with APC applied over finite cells only.
    Raises:
        ValueError: If matrix is not 2D square.
    """
    C = np.asarray(matrix, dtype=np.float32)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"matrix must be a 2D square matrix; got shape {C.shape}")

    finite_mask = np.isfinite(C)                          # [L, L]
    finite_count = int(finite_mask.sum())
    if finite_count == 0:
        return C.copy()

    finite_values = np.where(finite_mask, C, 0.0)        # [L, L]
    row_counts = finite_mask.sum(axis=1, keepdims=True)  # [L, 1]
    col_counts = finite_mask.sum(axis=0, keepdims=True)  # [1, L]
    row_sums = finite_values.sum(axis=1, keepdims=True, dtype=np.float64)
    col_sums = finite_values.sum(axis=0, keepdims=True, dtype=np.float64)
    C_i_mean = np.divide(
        row_sums,
        row_counts,
        out=np.zeros_like(row_sums, dtype=np.float64),
        where=row_counts > 0,
    )                                                    # [L, 1]
    C_j_mean = np.divide(
        col_sums,
        col_counts,
        out=np.zeros_like(col_sums, dtype=np.float64),
        where=col_counts > 0,
    )                                                    # [1, L]
    C_total_mean = float(finite_values.sum(dtype=np.float64) / finite_count)
    if abs(C_total_mean) < 1e-10:
        return C.copy()

    correction = (C_i_mean * C_j_mean) / C_total_mean    # [L, L]
    result = C.copy()
    result[finite_mask] = (
        C[finite_mask].astype(np.float64) - correction[finite_mask]
    ).astype(np.float32)
    return result.astype(np.float32, copy=False)


def apply_distance_apc(matrix: np.ndarray) -> np.ndarray:
    """Distance-stratified background correction for L×L coupling matrices.

    For each band ``d = |i - j|`` with ``d >= 1``, subtracts the band-mean
    ``mu_d = mean(C_ij | |i-j| = d)`` (computed over finite cells) from every
    entry on that band:

        C_ij_dist = C_ij - mu_{|i-j|}

    This removes the distance-dependent background that ordinary APC cannot —
    APC corrects column-mean and row-mean, but the diagonal-band local-LM
    bias of MLM-derived couplings is symmetric in (i, j) and concentrated at
    small ``|i-j|``, so it does not localise in particular columns. Use as
    an alternative or supplement to ``apply_apc`` for MLM scores.

    Diagonal entries (``i == j``) are preserved verbatim. Non-finite cells
    are passed through unchanged. Bands with no finite cells receive no
    correction.

    Args:
        matrix: L×L coupling matrix, any dtype (cast to float32 internally).
    Returns:
        L×L float32 ndarray with distance-stratified APC applied. Returns a
        new array; does not mutate input.
    Raises:
        ValueError: If matrix is not 2D square.
    """
    C = np.asarray(matrix, dtype=np.float32)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"matrix must be a 2D square matrix; got shape {C.shape}")

    L = C.shape[0]
    result = C.copy()
    for d in range(1, L):
        # Indices for the |i-j| = d band, both upper (i, i+d) and lower (i+d, i).
        i_idx = np.arange(L - d)
        j_idx = i_idx + d
        upper_vals = C[i_idx, j_idx]                     # [L-d]
        lower_vals = C[j_idx, i_idx]                     # [L-d]
        finite_upper = np.isfinite(upper_vals)
        finite_lower = np.isfinite(lower_vals)
        n_finite = int(finite_upper.sum() + finite_lower.sum())
        if n_finite == 0:
            continue
        band_sum = float(
            np.where(finite_upper, upper_vals, 0.0).sum(dtype=np.float64)
            + np.where(finite_lower, lower_vals, 0.0).sum(dtype=np.float64)
        )
        mu_d = band_sum / n_finite
        # Subtract mu_d only at finite cells; preserve NaN/inf elsewhere.
        upper_corr = upper_vals.astype(np.float64) - mu_d
        lower_corr = lower_vals.astype(np.float64) - mu_d
        result[i_idx[finite_upper], j_idx[finite_upper]] = (
            upper_corr[finite_upper].astype(np.float32)
        )
        result[j_idx[finite_lower], i_idx[finite_lower]] = (
            lower_corr[finite_lower].astype(np.float32)
        )
    return result.astype(np.float32, copy=False)
