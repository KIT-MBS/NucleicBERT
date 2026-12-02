"""Visualization functions for coevolution coupling matrices.

Pure-function module mirroring the apc.py / comparison.py template:
#! Torch-free at module level — accepts np.ndarray inputs only.
#! Never calls matplotlib.use() — would mutate global backend state.
#! Every fig.savefig() is followed by plt.close(fig) to prevent memory leaks.
#! Companion CSV + metadata JSON are written alongside every PNG.

Public API (all three exported from nucleicbert.coevolution):
    plot_heatmaps       — coupling heatmaps (optional contacts overlay)
    plot_distributions  — per-sequence metric distributions
    plot_summary        — summary bar chart (optional precision@K)
"""
from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from nucleicbert.coevolution._atomic import atomic_save_figure
from nucleicbert.coevolution.aggregate import pretty_baseline, pretty_method
from nucleicbert.coevolution.comparison import resolve_top_k
from nucleicbert.coevolution._overlay import _hit_miss_overlay


# ---------------------------------------------------------------------------
# FZ Jülich corporate palette (used for figure publication style consistency
# with the NucleicBERT manuscript). Hex codes from FZJ Corporate Design.
# ---------------------------------------------------------------------------
_JUELICH_BLUE_1 = "#023d6b"   # primary deep navy
_JUELICH_BLUE_2 = "#adbde3"   # primary light blue
_JUELICH_APRICOT = "#fab45a"
_JUELICH_RASPBERRY = "#eb5f73"

# Sequential cmap white -> light blue -> deep navy (replaces viridis for
# coupling/percentile heatmaps).
_JUELICH_SEQ_CMAP = LinearSegmentedColormap.from_list(
    "juelich_blues", ["#ffffff", _JUELICH_BLUE_2, _JUELICH_BLUE_1]
)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _upper_triangle_matrix(mat: np.ndarray) -> np.ndarray:
    """Return a copy of mat with lower triangle (i > j) AND diagonal set to NaN.

    Use for draw-time masking on heatmaps so matplotlib renders those cells as the
    cmap `set_bad` color. Does NOT mutate input.

    Args:
        mat: [L, L] square matrix.
    Returns:
        [L, L] float64 matrix with lower triangle and diagonal set to NaN.
    """
    out = mat.astype(np.float64, copy=True)                            # [L, L]
    L = out.shape[0]
    tril_mask = np.tril(np.ones((L, L), dtype=bool), k=0)              # below-or-on diagonal
    out[tril_mask] = np.nan
    return out                                                          # [L, L]


def _upper_triangle_percentile(mat: np.ndarray) -> np.ndarray:
    """Rank-normalize upper-triangle finite values to [0, 1]; NaN elsewhere.

    Heatmap rendering uses percentile rank so methods on
    different unit scales (logprob in nats, JSD in [0,1], ensemble in
    APC-of-mean-rank with negative values) produce visually comparable plots.
    The companion CSV continues to record the raw matrix for reproducibility;
    only the on-screen colour mapping changes.

    Mirrors ``visualization_extras._quantile_normalize_upper_tri`` but stays
    in this module to avoid pulling extras into the visualization import path.
    """
    L = mat.shape[0]
    out = np.full((L, L), np.nan, dtype=np.float64)
    iu, ju = np.triu_indices(L, k=1)
    vals = mat[iu, ju].astype(np.float64)
    finite_mask = np.isfinite(vals)
    finite_vals = vals[finite_mask]
    n = len(finite_vals)
    if n < 2:
        return out
    order = np.argsort(finite_vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n)
    ranks /= (n - 1)
    finite_positions = np.flatnonzero(finite_mask)
    out[iu[finite_positions], ju[finite_positions]] = ranks
    return out


def _precision_at_k(
    matrix: np.ndarray,
    contacts: np.ndarray,
    k: int | None,
    *,
    min_sep: int = 1,
) -> float:
    """Precision@K over upper-triangle pairs.

    Args:
        matrix: [L, L] averaged coupling matrix.
        contacts: [N, 2] int array of known (i, j) contact pairs, 0-indexed.
        k: Number of top-scoring upper-triangle pairs to check. When None,
            defaults to min(L, n_pairs_after_min_sep_filter) for this matrix.
        min_sep: minimum ``j - i``. Default 1 (existing behaviour — diagonal
            excluded only). Pairs with ``|i - j| < min_sep`` are removed from
            both the candidate pool and the contact-set match.
    Returns:
        hits / k as a Python float in [0, 1].
    """
    if int(min_sep) < 1:
        raise ValueError(f"min_sep must be >= 1; got {min_sep}")
    L = matrix.shape[0]
    triu_i, triu_j = np.triu_indices(L, k=int(min_sep))                # j - i >= min_sep
    vals = matrix[triu_i, triu_j]                                      # [N_pairs]
    n_pairs = len(vals)
    k_use = resolve_top_k(n_pairs, k, default_length=L)
    if k_use < 1:
        raise ValueError(f"k must be in [1, {n_pairs}]; got {k_use}")
    # Handle NaN cells: treat as -inf so they sort to the bottom and never score.
    vals = np.where(np.isnan(vals), -np.inf, vals)
    top_k_pos = np.argsort(vals)[-k_use:]                              # indices into triu
    contact_set: set[tuple[int, int]] = set()
    for c in contacts:
        contact_set.add((int(c[0]), int(c[1])))
        contact_set.add((int(c[1]), int(c[0])))
    hits = sum(
        1 for pos in top_k_pos
        if (int(triu_i[pos]), int(triu_j[pos])) in contact_set
    )
    return float(hits) / float(k_use)


def _write_heatmap_companions(
    method: str, matrix: np.ndarray, output_dir: Path
) -> tuple[Path, Path]:
    """Write heatmap CSV and metadata JSON alongside the PNG.

    Args:
        method: Name of the coupling method (used as filename stem).
        matrix: [L, L] full (unmasked) coupling matrix — raw values preserved.
        output_dir: Directory in which to write files.
    Returns:
        (csv_path, json_path) as Path objects.
    """
    L = matrix.shape[0]

    # CSV schema — header row ["", 0, 1, ..., L-1]; data rows [i, v0, v1, ...]
    csv_path = output_dir / f"{method}.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([""] + list(range(L)))
        for i in range(L):
            writer.writerow([i] + matrix[i, :].tolist())

    # JSON metadata
    json_path = output_dir / f"{method}_meta.json"
    metadata = {
        "plot_type": "heatmap",
        "title": f"Coupling matrix — {method}",
        "axes": {"xlabel": "Position j", "ylabel": "Position i"},
        "columns": [
            {"name": str(j), "description": f"Coupling value at column {j}", "units": "a.u."}
            for j in range(L)
        ],
        "csv_file": f"{method}.csv",
    }
    with json_path.open("w") as fh:
        json.dump(metadata, fh, indent=2)

    return csv_path, json_path


def _write_distribution_companions(
    metric: str,
    per_seq_metrics_for_metric: dict,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write distribution CSV and metadata JSON.

    Args:
        metric: Metric name (e.g. "spearman_r" or "topk_overlap").
        per_seq_metrics_for_metric: dict[method][baseline] = list[float] for this metric.
        output_dir: Directory in which to write files.
    Returns:
        (csv_path, json_path) as Path objects.
    """
    csv_path = output_dir / f"{metric}.csv"
    fieldnames = ["sequence_idx", "method", "baseline", "value"]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for method, baselines in per_seq_metrics_for_metric.items():
            for baseline, values in baselines.items():
                for seq_idx, value in enumerate(values):
                    writer.writerow({
                        "sequence_idx": seq_idx,
                        "method": method,
                        "baseline": baseline,
                        "value": value,
                    })

    json_path = output_dir / f"{metric}_meta.json"
    metadata = {
        "plot_type": "distribution",
        "title": f"{metric} distribution across MSA sequences",
        "axes": {"xlabel": "Baseline", "ylabel": metric},
        "columns": [
            {"name": "sequence_idx", "description": "MSA sequence index", "units": "index"},
            {"name": "method", "description": "MLM coupling method", "units": "categorical"},
            {
                "name": "baseline",
                "description": "Comparison baseline (mi or dca)",
                "units": "categorical",
            },
            {
                "name": "value",
                "description": f"{metric} value for this (seq, method, baseline) combination",
                "units": "a.u.",
            },
        ],
        "csv_file": f"{metric}.csv",
    }
    with json_path.open("w") as fh:
        json.dump(metadata, fh, indent=2)

    return csv_path, json_path


def _write_summary_companions(
    summary_stats: dict,
    output_dir: Path,
    extra_rows: list[dict],
) -> tuple[Path, Path]:
    """Write summary CSV and metadata JSON.

    Args:
        summary_stats: dict[method][baseline][metric] = {"mean": float, "std": float}.
        output_dir: Directory in which to write files.
        extra_rows: Additional pre-formatted dicts (e.g. precision@K rows) appended
            after the main rows. Each dict must have keys: method, baseline, metric,
            mean, std.
    Returns:
        (csv_path, json_path) as Path objects.
    """
    csv_path = output_dir / "summary.csv"
    fieldnames = ["method", "baseline", "metric", "mean", "std"]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for method, baselines in summary_stats.items():
            for baseline, metrics in baselines.items():
                for metric, stats in metrics.items():
                    writer.writerow({
                        "method": method,
                        "baseline": baseline,
                        "metric": metric,
                        "mean": stats["mean"],
                        "std": stats["std"],
                    })
        for row in extra_rows:
            writer.writerow(row)

    json_path = output_dir / "summary_meta.json"
    metadata = {
        "plot_type": "summary",
        "title": "Summary metrics per method",
        "axes": {"xlabel": "Method", "ylabel": "Mean value"},
        "columns": [
            {"name": "method", "description": "MLM coupling method name", "units": "categorical"},
            {
                "name": "baseline",
                "description": "Comparison baseline (mi, dca, or none for precision@K)",
                "units": "categorical",
            },
            {
                "name": "metric",
                "description": "Metric name (spearman_r, topk_overlap, or precision_at_k)",
                "units": "categorical",
            },
            {"name": "mean", "description": "Mean value of the metric", "units": "a.u."},
            {"name": "std", "description": "Standard deviation of the metric", "units": "a.u."},
        ],
        "csv_file": "summary.csv",
    }
    with json_path.open("w") as fh:
        json.dump(metadata, fh, indent=2)

    return csv_path, json_path


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def plot_heatmaps(
    matrices: dict[str, np.ndarray],
    output_dir: str,
    contacts: Optional[np.ndarray] = None,
    top_k: int | None = None,
    dpi: int = 300,
    *,
    min_sep: int = 1,
) -> list[Path]:
    """Plot contact-map-style heatmaps for each coupling matrix.

    Upper-triangle NaN masking is applied at draw time; the companion CSV preserves
    the full matrix for reproducibility. When contacts are provided, hit/miss
    markers are overlaid on each PNG without creating new files.

    Args:
        matrices: dict mapping method name to [L, L] coupling matrix (np.ndarray).
        output_dir: Directory where PNGs, CSVs, and JSON metadata are written.
        contacts: Optional [N, 2] int array of known (i, j) contact pairs (0-indexed).
            If provided, hit/miss markers are overlaid on every heatmap: green "o"
            for contacts in the top-K (hit), red "x" for contacts not in the top-K
            (miss).
        top_k: Top-K size for hit/miss classification. Default None resolves per
            method to ``min(L, n_upper_tri_pairs)`` via ``resolve_top_k``. Explicit
            values must satisfy ``1 <= top_k <= n_upper_tri_pairs`` or ValueError
            is raised from ``resolve_top_k``. Same K as
            ``summary.png`` precision@K, so hit counts on heatmaps match the
            precision@K scalar.
        dpi: PNG resolution in dots per inch.
    Returns:
        list[Path] — 3 * N_methods entries in order [PNG, CSV, JSON] per method.
    Raises:
        ValueError: If matrices is empty or any value is not a 2D square ndarray.
    """
    if not matrices:
        raise ValueError("matrices must be a non-empty dict")

    for method, matrix in matrices.items():
        if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
            raise ValueError(
                f"{method}: expected 2D square matrix, got shape "
                f"{getattr(matrix, 'shape', type(matrix))}"
            )
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError(
                f"{method}: expected 2D square matrix, got shape {matrix.shape}"
            )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []

    for method, matrix in matrices.items():
        # Render percentile rank instead of raw values so
        # that the four MLM heatmaps (logprob/mutation/jsd/ensemble) are on
        # the same colour scale. Raw matrix is preserved in the companion CSV.
        masked = _upper_triangle_percentile(matrix)                    # [L, L] in [0, 1]

        cmap = _JUELICH_SEQ_CMAP.copy()
        cmap.set_bad(color="white")

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(
            masked, cmap=cmap, vmin=0.0, vmax=1.0,
            aspect="equal", interpolation="nearest",
        )
        ax.set_title(f"Coupling matrix — {pretty_method(method)}")
        ax.set_xlabel("Position j")
        ax.set_ylabel("Position i")
        fig.colorbar(im, ax=ax, shrink=0.8, label="coupling percentile")

        if contacts is not None:
            # Hit/miss partition of known contacts.
            # K resolves to top_k (explicit) or min(L, n_pairs) (default) — same
            # K as summary.png precision@K for consistency.
            _hit_miss_overlay(ax, matrix, contacts, top_k, min_sep=min_sep)
            ax.legend(loc="upper right", fontsize=7)

        png_path = out_path / f"{method}.png"
        atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

        csv_path, json_path = _write_heatmap_companions(method, matrix, out_path)
        written.extend([png_path, csv_path, json_path])

    return written


def plot_distributions(
    per_seq_metrics: dict[str, dict[str, dict[str, list[float]]]],
    output_dir: str,
    dpi: int = 300,
    *,
    point_colors: dict[str, np.ndarray] | None = None,
) -> list[Path]:
    """Plot violin distributions of per-sequence comparison metrics.

    One figure per metric, with one subplot per method and two violins per subplot
    (one per baseline). Companion CSV and metadata JSON written per metric.

    Args:
        per_seq_metrics: dict[metric][method][baseline] = list[float].
            Keys at top level are metric names (e.g. "spearman_r", "topk_overlap").
        output_dir: Directory where PNGs, CSVs, and JSON metadata are written.
        dpi: PNG resolution in dots per inch.
        point_colors: Optional dict mapping method name -> np.ndarray of shape
            [n_msa_seqs] (float in [0.0, 1.0]). When provided, each per-method
            violin is overlaid with a strip-plot where each dot's colour is its
            point_colors[method] value mapped through the Jülich-blues cmap with
            vmin=0.0 / vmax=1.0 (Jaccard-distance bounded scale).
            When None (default), no strip-plot is drawn — behaviour is
            bit-identical to calling without point_colors.
            point_colors[method] length MUST equal the per-method per-seq value
            array length; mismatch raises ValueError.
    Returns:
        list[Path] — 3 entries per metric (PNG + CSV + JSON), in metric iteration order.
    Raises:
        ValueError: If any baseline list is empty (seaborn KDE fails on empty data).
        ValueError: If point_colors[method] shape does not match per-baseline length.
    """
    if not per_seq_metrics:
        raise ValueError("per_seq_metrics must be a non-empty dict")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []

    for metric, methods_dict in per_seq_metrics.items():
        if not methods_dict:
            raise ValueError(f"per_seq_metrics[{metric}] has no methods")

        # Validate and build tidy DataFrame
        records: list[dict] = []
        for method, baselines_dict in methods_dict.items():
            if not baselines_dict:
                raise ValueError(f"per_seq_metrics[{metric}][{method}] has no baselines")
            for baseline, values in baselines_dict.items():
                if not values:
                    raise ValueError(
                        f"per_seq_metrics[{metric}][{method}][{baseline}] is empty; "
                        "cannot draw violin"
                    )
                for seq_idx, value in enumerate(values):
                    records.append({
                        "sequence_idx": seq_idx,
                        "method": method,
                        "baseline": baseline,
                        "value": value,
                    })

        df = pd.DataFrame.from_records(records)
        methods = list(methods_dict.keys())

        fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 5), sharey=True)
        # matplotlib returns scalar Axes when ncols=1 — Pattern 4 fallback
        if len(methods) == 1:
            axes = [axes]

        for ax, method in zip(axes, methods):
            sub_df = df[df["method"] == method]
            sns.violinplot(
                data=sub_df,
                x="baseline",
                y="value",
                ax=ax,
                inner=None,
                hue="baseline",
                legend=False,
                palette={"mi": _JUELICH_BLUE_1, "dca": _JUELICH_APRICOT},
            )
            # Optional MARS-distance overlay. Default point_colors=None
            # draws nothing extra (no scatter draw,
            # no random state allocation, no colormap import).
            if point_colors is not None and method in point_colors:
                # Validate length matches the per-method per-seq value array.
                # Use the first baseline's value list as the reference length
                # (mi and dca arrays must be same length per existing schema).
                colors_arr = np.asarray(point_colors[method], dtype=np.float64)
                expected_len_per_baseline = len(sub_df[sub_df["baseline"] == "mi"])
                if expected_len_per_baseline == 0:
                    # Fall back to first available baseline length.
                    first_baseline = sub_df["baseline"].iloc[0]
                    expected_len_per_baseline = len(sub_df[sub_df["baseline"] == first_baseline])
                if colors_arr.shape != (expected_len_per_baseline,):
                    raise ValueError(
                        f"plot_distributions: point_colors[{method!r}] shape "
                        f"{colors_arr.shape} does not match per-baseline length "
                        f"{expected_len_per_baseline} (n_msa_seqs)."
                    )
                rng = np.random.RandomState(0)
                sc = None
                for b_idx, baseline in enumerate(("mi", "dca")):
                    ys = sub_df[sub_df["baseline"] == baseline]["value"].to_numpy()
                    if ys.size == 0:
                        continue
                    xs = b_idx + rng.uniform(-0.1, 0.1, size=len(ys))
                    sc = ax.scatter(
                        xs, ys, c=colors_arr, cmap=_JUELICH_SEQ_CMAP,
                        vmin=0.0, vmax=1.0, s=20, edgecolors="black",
                        linewidths=0.5, zorder=3,
                    )
                # Single colorbar per subplot.
                # Skip if no scatter was drawn (no baselines in the expected set).
                if sc is not None:
                    plt.colorbar(sc, ax=ax, label="MARS distance")
            ax.set_title(pretty_method(method))
            ax.set_xlabel("Baseline")
            ax.set_ylabel(metric)
            xtick_labels = [t.get_text() for t in ax.get_xticklabels()]
            ax.set_xticks(ax.get_xticks())
            ax.set_xticklabels([pretty_baseline(t) for t in xtick_labels])

        fig.tight_layout()
        png_path = out_path / f"{metric}.png"
        atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

        csv_path, json_path = _write_distribution_companions(
            metric, methods_dict, out_path
        )
        written.extend([png_path, csv_path, json_path])

    return written


def plot_summary(
    summary_stats: dict[str, dict[str, dict[str, dict[str, float]]]],
    output_dir: str,
    contacts: Optional[np.ndarray] = None,
    matrices: Optional[dict[str, np.ndarray]] = None,
    k: Optional[int] = None,
    dpi: int = 300,
    *,
    min_sep: int = 1,
) -> list[Path]:
    """Plot grouped-bar summary chart of mean ± std per (method, baseline, metric).

    When contacts and matrices are both provided, precision@K is computed per method
    and added as extra rows to the companion CSV. An additional subplot is
    added to the figure for precision@K values.

    Args:
        summary_stats: dict[method][baseline][metric] = {"mean": float, "std": float}.
        output_dir: Directory where PNG, CSV, and JSON metadata are written.
        contacts: Optional [N, 2] int array of known contact pairs (0-indexed).
            When provided, matrices must also be provided.
        matrices: Optional dict mapping method name to [L, L] coupling matrix.
            Required when contacts is provided.
        k: Number of top-scoring pairs for precision@K. Defaults to
            min(L, n_pairs) per matrix; explicit values must satisfy
            1 <= k <= n_pairs for each matrix.
        dpi: PNG resolution in dots per inch.
    Returns:
        list[Path] — exactly 3 entries: [PNG, CSV, JSON].
    Raises:
        ValueError: If summary_stats is empty, or contacts provided without matrices.
    """
    if not summary_stats:
        raise ValueError("summary_stats must be a non-empty dict")
    if contacts is not None and matrices is None:
        raise ValueError(
            "matrices must be provided when contacts is passed "
            "(precision@K requires the coupling matrices)"
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Compute precision@K extra rows — iterate over matrices keys, not summary_stats keys,
    # so every provided matrix gets a precision@K score regardless of summary_stats coverage.
    extra_rows: list[dict] = []
    if contacts is not None and matrices is not None:
        for method, mat in matrices.items():
            p = _precision_at_k(mat, contacts, k, min_sep=min_sep)
            extra_rows.append({
                "method": method,
                "baseline": "none",
                "metric": "precision_at_k",
                "mean": f"{p:.6f}",
                "std": "0.0",
            })

    # Build grouped bar chart
    methods = list(summary_stats.keys())
    baselines = ["mi", "dca"]
    metrics_to_plot = ["spearman_r", "topk_overlap"]

    n_subplots = len(metrics_to_plot) + (1 if extra_rows else 0)
    fig, axes = plt.subplots(1, n_subplots, figsize=(6 * n_subplots, 5))
    if n_subplots == 1:
        axes = [axes]

    x = np.arange(len(methods))                                        # [N_methods]
    width = 0.35

    for subplot_idx, metric in enumerate(metrics_to_plot):
        ax = axes[subplot_idx]
        for b_idx, baseline in enumerate(baselines):
            means = np.array([
                summary_stats[m][baseline][metric]["mean"]
                for m in methods
            ])                                                          # [N_methods]
            stds = np.array([
                summary_stats[m][baseline][metric]["std"]
                for m in methods
            ])                                                          # [N_methods]
            offset = (b_idx - 0.5) * width
            ax.bar(
                x + offset,
                means,
                width,
                label=pretty_baseline(baseline),
                yerr=stds,
                capsize=4,
            )
        ax.set_title(metric)
        ax.set_xlabel("Method")
        ax.set_ylabel("Mean value")
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels([pretty_method(m) for m in methods], rotation=15)
        ax.legend()

    # Precision@K subplot (if present)
    if extra_rows:
        ax = axes[-1]
        heights = [float(row["mean"]) for row in extra_rows]           # [N_methods]
        row_methods = [row["method"] for row in extra_rows]
        x_pak = np.arange(len(row_methods))                             # [N_methods]
        ax.bar(x_pak, heights, width=0.5)
        ax.set_title("precision_at_k")
        ax.set_xlabel("Method")
        ax.set_ylabel("Precision@K")
        ax.set_xticks(x_pak)
        ax.set_xticklabels([pretty_method(m) for m in row_methods], rotation=15)

    fig.tight_layout()
    png_path = out_path / "summary.png"
    atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    csv_path, json_path = _write_summary_companions(summary_stats, out_path, extra_rows)

    return [png_path, csv_path, json_path]
