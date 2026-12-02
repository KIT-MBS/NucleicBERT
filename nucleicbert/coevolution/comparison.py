"""Comparison metrics for L×L coupling matrices.

Pure NumPy — no torch / scipy dependency, mirroring apc.py.
Both functions operate on the upper triangle only (i < j pairs) to avoid
double-counting symmetric matrix entries and to exclude the diagonal.

The ``min_sep`` parameter (default 1 — back-compatible) restricts the upper
triangle to pairs with ``j - i >= min_sep``. Use ``min_sep >= 6`` to suppress
short-range agreement that is dominated by local language-model bias when
comparing MLM-derived couplings to MI/DCA — see analysis report.

Public API:
    spearman_r   — Spearman rank correlation between two L×L matrices.
    topk_overlap — Fraction of top-K upper-triangle pairs shared.
"""
from __future__ import annotations

import numpy as np


def _upper_triangle_values(
    A: np.ndarray, B: np.ndarray, *, min_sep: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Extract validated upper-triangle values from two square matrices.

    Args:
        A, B: matching [L, L] square matrices.
        min_sep: minimum sequence separation ``j - i``; default 1 (the
            existing behaviour — excludes only the diagonal). ``min_sep >= 6``
            is the recommended setting for MLM-vs-MSA comparisons.
    """
    A = np.asarray(A, dtype=np.float32)
    B = np.asarray(B, dtype=np.float32)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be a 2D square matrix; got shape {A.shape}")
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError(f"B must be a 2D square matrix; got shape {B.shape}")
    if A.shape != B.shape:
        raise ValueError(
            f"A and B must have the same shape; got {A.shape} vs {B.shape}"
        )
    if int(min_sep) < 1:
        raise ValueError(f"min_sep must be >= 1; got {min_sep}")

    idx = np.triu_indices(A.shape[0], k=int(min_sep))    # j - i >= min_sep
    a_vals = A[idx]                                      # [N_pairs]
    b_vals = B[idx]                                      # [N_pairs]
    bad_a = np.flatnonzero(~np.isfinite(a_vals))
    if bad_a.size:
        pos = int(bad_a[0])
        raise ValueError(
            "A upper triangle contains non-finite value at "
            f"({int(idx[0][pos])}, {int(idx[1][pos])})"
        )
    bad_b = np.flatnonzero(~np.isfinite(b_vals))
    if bad_b.size:
        pos = int(bad_b[0])
        raise ValueError(
            "B upper triangle contains non-finite value at "
            f"({int(idx[0][pos])}, {int(idx[1][pos])})"
        )
    return a_vals, b_vals


def _average_rank(v: np.ndarray) -> np.ndarray:
    """Average ranks for exact ties, matching standard Spearman semantics."""
    order = np.argsort(v, kind="mergesort")              # [N]
    sorted_vals = v[order]                               # [N]
    ranks = np.empty(len(v), dtype=np.float64)           # [N]

    start = 0
    while start < len(v):
        end = start + 1
        while end < len(v) and sorted_vals[end] == sorted_vals[start]:
            end += 1
        avg_rank = 0.5 * (start + 1 + end)              # 1-based average rank
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def resolve_top_k(n_pairs: int, k: int | None, *, default_length: int) -> int:
    """Resolve an optional top-K request against the available upper-triangle pairs.

    Args:
        n_pairs: Number of valid upper-triangle pairs available for scoring.
        k: Optional explicit top-K request. When None, the caller's default length
            is capped to the available pair count.
        default_length: Default matrix length used when k is omitted.
    Returns:
        A resolved K value suitable for top-K metrics.
    Raises:
        ValueError: If an explicit k is outside [1, n_pairs].
    """
    n_pairs = int(n_pairs)
    if k is None:
        return min(int(default_length), n_pairs)

    k_int = int(k)
    if not (1 <= k_int <= n_pairs):
        raise ValueError(f"k must be in [1, {n_pairs}]; got {k_int}")
    return k_int


def spearman_r(A: np.ndarray, B: np.ndarray, *, min_sep: int = 1) -> float:
    """Spearman rank correlation over upper-triangle pairs of two L×L matrices.

    Operates on ``j - i >= min_sep`` pairs only. Exact ties are
    handled with average ranks; Spearman ρ is then computed as the Pearson
    correlation of those rank vectors.

    Args:
        A: [L, L] coupling matrix, any numeric dtype (cast to float32 internally).
        B: [L, L] coupling matrix, same shape as A.
        min_sep: minimum ``j - i``. Default 1 (existing behaviour — diagonal
            excluded only). ``min_sep >= 6`` suppresses short-range
            agreement dominated by local language-model bias.
    Returns:
        Spearman ρ in [-1.0, 1.0] as a Python float.
    Raises:
        ValueError: if A/B are not matching square matrices, upper-triangle
            inputs contain non-finite values, there are fewer than 2
            upper-triangle pairs, or the rank variance is zero.
    """
    a_vals, b_vals = _upper_triangle_values(A, B, min_sep=min_sep)  # [N_pairs], [N_pairs]
    n = len(a_vals)
    if n < 2:
        raise ValueError(f"Need at least 2 upper-triangle pairs; got {n}")

    ra = _average_rank(a_vals)                           # [N_pairs]
    rb = _average_rank(b_vals)                           # [N_pairs]
    ra_centered = ra - ra.mean()
    rb_centered = rb - rb.mean()
    denom = float(np.linalg.norm(ra_centered) * np.linalg.norm(rb_centered))
    if denom < 1e-12:
        raise ValueError("Spearman correlation is undefined for constant upper-triangle ranks")

    rho = float(np.dot(ra_centered, rb_centered) / denom)
    return float(np.clip(rho, -1.0, 1.0))


def topk_overlap(A: np.ndarray, B: np.ndarray, k: int, *, min_sep: int = 1) -> float:
    """Top-K overlap between two coupling matrices over upper-triangle pairs.

    Computes |Top_K(A) ∩ Top_K(B)| / K where Top_K selects the k highest-valued
    upper-triangle pairs satisfying ``j - i >= min_sep``. Returns a
    float in [0, 1].

    Args:
        A: [L, L] coupling matrix, any numeric dtype (cast to float32 internally).
        B: [L, L] coupling matrix, same shape as A.
        k: Number of top pairs to compare. Must satisfy
            1 <= k <= n_pairs_after_min_sep_filter.
        min_sep: minimum ``j - i``. Default 1 (existing behaviour — diagonal
            excluded only).
    Returns:
        Overlap fraction in [0.0, 1.0] as a Python float.
    Raises:
        ValueError: if inputs are invalid square matrices, upper-triangle
            inputs contain non-finite values, or k is out of range.
    """
    a_vals, b_vals = _upper_triangle_values(A, B, min_sep=min_sep)  # [N_pairs], [N_pairs]
    n_pairs = len(a_vals)
    k_use = resolve_top_k(n_pairs, int(k), default_length=n_pairs)
    # argsort ascending → last k indices address the k largest values.
    a_top = set(np.argsort(a_vals)[-k_use:].tolist())
    b_top = set(np.argsort(b_vals)[-k_use:].tolist())
    return float(len(a_top & b_top)) / float(k_use)
