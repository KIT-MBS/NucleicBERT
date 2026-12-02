"""Shared hit/miss contact overlay helper for coevolution heatmap plots.

Green = known contact that IS in the top-K of the coupling matrix (hit).
Red   = known contact that is NOT in the top-K (miss).
K = resolve_top_k(n_upper_tri_pairs, top_k, default_length=L) -- SAME K as the
precision@K scalar reported in summary.png / visualization_summary.json
(non-negotiable: a green-dot count that disagrees with precision_at_k * K means
the story is incoherent).

This module is matplotlib-axis-consuming (the caller supplies an already-drawn
Axes). matplotlib itself is NOT imported here -- the `ax` argument is
duck-typed. That keeps this helper importable from both visualization.py (which
already pulls matplotlib) and visualization_extras.py without
dragging additional module-level imports into the dependency graph.

Private helpers like this one are accessed via direct submodule import from
visualization.py and visualization_extras.py; the PUBLIC plot symbols in
__init__.py's _LAZY_SYMBOLS stay unchanged.

Contacts array canonicalization: _parse_contacts in
pipeline.py:46-74 does NOT sort (i, j) into i<j order -- whatever the TSV had,
that is what lands in the array. This helper canonicalizes to i<j before the
upper-triangle set lookup so user-supplied TSVs with mixed order still render
correctly.
"""
from __future__ import annotations

import numpy as np

from nucleicbert.coevolution.comparison import resolve_top_k


__all__ = ["_hit_miss_overlay"]


def _hit_miss_overlay(
    ax,
    matrix: np.ndarray,
    contacts: np.ndarray,
    k: int | None,
    *,
    min_sep: int = 1,
) -> None:
    """Scatter green (hit) / red (miss) markers for known contacts on a heatmap axis.

    Modifies ``ax`` in-place by calling ``ax.scatter(...)`` once for misses (if any)
    and once for hits (if any). Misses are drawn FIRST so green hit dots layer on top
    of any red miss crosses they happen to coincide with (also reinforced by zorder).
    Does NOT call ``fig.savefig`` or ``plt.close``. The caller owns the figure
    lifecycle.

    Args:
        ax: matplotlib Axes on which a coupling-matrix imshow has already been drawn.
        matrix: [L, L] coupling matrix (raw values -- ranks only; NaN treated as -inf).
        contacts: [N, 2] int array of known (i, j) pairs, 0-indexed. Order within
            each row is arbitrary -- this helper canonicalizes to i<j.
        k: top-K size for hit/miss classification. None -> resolve_top_k default
            (min(L, n_upper_tri_pairs_after_min_sep_filter)). Explicit values
            must satisfy ``1 <= k <= n_pairs`` or resolve_top_k raises ValueError.
        min_sep: minimum ``j - i`` for the candidate top-K pool AND for the
            contact set used to classify hits vs. misses. Default 1 (existing
            behaviour). When ``min_sep > 1``, contacts with
            ``|i - j| < min_sep`` are dropped from the overlay entirely (not
            shown as hit or miss) so the visual matches the metric.

    Raises:
        ValueError: on invalid matrix shape (not 2D square), out-of-range
            ``k``, or ``min_sep < 1``.
    """
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"_hit_miss_overlay: matrix must be 2D square; got {matrix.shape}"
        )
    if int(min_sep) < 1:
        raise ValueError(f"_hit_miss_overlay: min_sep must be >= 1; got {min_sep}")
    L = matrix.shape[0]

    iu, ju = np.triu_indices(L, k=int(min_sep))         # j - i >= min_sep
    vals = matrix[iu, ju]                               # [n_pairs]
    # NaN cells sort to the bottom (never rank into top-K). Mirrors
    # visualization._precision_at_k.
    vals = np.where(np.isnan(vals), -np.inf, vals)
    n_pairs = len(vals)
    k_use = resolve_top_k(n_pairs, k, default_length=L)

    # Top-K argsort -> positions into (iu, ju). Wrap in a set for O(1) pair lookup.
    top_k_pos = np.argsort(vals)[-k_use:]
    top_k_pairs: set[tuple[int, int]] = {
        (int(iu[p]), int(ju[p])) for p in top_k_pos
    }

    hits_x: list[int] = []
    hits_y: list[int] = []
    miss_x: list[int] = []
    miss_y: list[int] = []
    for c in contacts:
        a, b = int(c[0]), int(c[1])
        if a > b:
            a, b = b, a                                 # canonicalize i<j
        if (b - a) < int(min_sep):
            continue                                    # out-of-scope contact
        # matplotlib convention: x-axis = column index j, y-axis = row index i.
        if (a, b) in top_k_pairs:
            hits_x.append(b)
            hits_y.append(a)
        else:
            miss_x.append(b)
            miss_y.append(a)

    # Always emit BOTH collections (even when one is empty) so downstream
    # callers can count exactly 2 PathCollection entries per heatmap. Misses
    # are drawn first (index 0) and hits second (index 1) so the green hit
    # dots layer on top of any coincident red miss crosses; the higher
    # ``zorder`` on hits reinforces this independent of draw order. Empty
    # collections render as a no-op visually but preserve the
    # partition-invariant assertion (sum of offsets == len(contacts ∩ scope))
    # in the tests.
    hit_label = (
        f"Hit (top-{k_use}, |i-j|>={int(min_sep)})"
        if int(min_sep) > 1 else "Hit (top-K)"
    )
    ax.scatter(
        miss_x, miss_y,
        marker="x", s=25, c="red",
        linewidths=1.0,
        zorder=5, label="Miss",
    )
    ax.scatter(
        hits_x, hits_y,
        marker="o", s=25, c="lime",
        edgecolors="black", linewidths=0.5,
        zorder=6, label=hit_label,
    )
