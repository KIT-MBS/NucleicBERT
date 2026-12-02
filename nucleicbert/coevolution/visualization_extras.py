"""Per-family publication plots for coevolution coupling matrices.

Pure-function module mirroring the visualization.py template:
#! Torch-free at module level -- accepts np.ndarray inputs only.
#! Never calls matplotlib.use().
#! Every fig.savefig() goes through atomic_save_figure.
#! Every fig.savefig() is followed by plt.close(fig) to prevent memory leaks.
#! Companion CSV + metadata JSON written alongside every PNG.

Public API (each entry is registered in _LAZY_SYMBOLS):
    plot_triptych       -- [BERT | MI | DCA] triptych with shared viridis
                          cmap + quantile-normalized percentile colorbar + hit/miss
                          overlay on every panel
    plot_apc_ablation   -- pre-APC vs post-APC 2-panel heatmap per BERT
                          method with shared cmap + hit/miss overlay on both panels
    plot_method_correlation
    plot_paired_scatter
    plot_pr_roc
    plot_precision_stratified
    plot_calibration
    plot_attention_per_layer -- per-layer max-Spearman vs MI/DCA
                                 baseline (2 traces, x = layer index, single subplot)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from nucleicbert.coevolution._atomic import atomic_save_figure
from nucleicbert.coevolution._overlay import _hit_miss_overlay
from nucleicbert.coevolution.aggregate import pretty_baseline, pretty_method
from nucleicbert.coevolution.comparison import spearman_r, resolve_top_k


# ---------------------------------------------------------------------------
# FZ Jülich corporate palette (figure style consistency with the NucleicBERT
# manuscript). Hex codes from FZJ Corporate Design.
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
# Diverging cmap raspberry -> white -> deep navy (replaces RdBu_r for
# Spearman correlation heatmaps).
_JUELICH_DIV_CMAP = LinearSegmentedColormap.from_list(
    "juelich_div", [_JUELICH_RASPBERRY, "#ffffff", _JUELICH_BLUE_1]
)


__all__ = [
    "plot_triptych",
    "plot_apc_ablation",
    "plot_method_correlation",
    "plot_paired_scatter",
    "plot_pr_roc",
    "plot_precision_stratified",
    "plot_calibration",
    "plot_attention_per_layer",
    # accuracy-vs-MARS-similarity scatter.
    "plot_accuracy_vs_similarity",
]


# ---------------------------------------------------------------------------
# Distance-band constants: short / medium / long distance bands.
# ---------------------------------------------------------------------------

_BANDS: tuple[tuple[str, int, int | None], ...] = (
    ("short",  6,  11),
    ("medium", 12, 23),
    ("long",   24, None),   # None = unbounded upper
)


# ---------------------------------------------------------------------------
# Shared private helpers
# ---------------------------------------------------------------------------


def _quantile_normalize_upper_tri(matrix: np.ndarray) -> np.ndarray:
    """Rank-normalize upper-triangle values to [0,1]; leave lower+diag as NaN.

    Used by triptych, APC ablation, and calibration. Only FINITE values
    participate in the argsort; NaN cells stay NaN so cmap.set_bad("white")
    renders gap columns as background instead of painting them as the
    highest percentile.

    Args:
        matrix: [L, L] coupling matrix.
    Returns:
        [L, L] float64 matrix. Upper-tri finite cells = rank in [0,1].
        Lower-tri + diagonal + any NaN upper-tri cells = NaN.
    """
    L = matrix.shape[0]
    out = np.full((L, L), np.nan, dtype=np.float64)
    iu, ju = np.triu_indices(L, k=1)
    vals = matrix[iu, ju].astype(np.float64)
    finite_mask = np.isfinite(vals)
    finite_vals = vals[finite_mask]
    n = len(finite_vals)
    if n < 2:
        # Zero or one finite cell: nothing to rank, return all NaN.
        return out
    # Argsort-of-argsort for dense [0..n-1] ranks.
    order = np.argsort(finite_vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n)
    ranks /= (n - 1)   # normalize to [0,1]
    # Write ranks back to corresponding upper-tri positions; non-finite cells
    # stay NaN.
    finite_positions = np.flatnonzero(finite_mask)
    out[iu[finite_positions], ju[finite_positions]] = ranks
    return out


def _atomic_write_text(target: Path, data: str, tmp_suffix: str) -> None:
    """Atomic text-file write mirroring the aggregate.py / baselines_cache.save template.

    Writes data to `{target}{tmp_suffix}`, integrity-checks via stat().st_size>0,
    then replaces target. On BaseException, unlinks the .tmp file before re-raise
    so KeyboardInterrupt / SystemExit leave no partial files on disk.

    Args:
        target: Final destination path.
        data: String to write (encoded via default UTF-8).
        tmp_suffix: Suffix appended to target for the .tmp intermediate (e.g.
            ".tmp.csv"). Preserves original extension so
            cleanup globs discover orphans.
    Raises:
        RuntimeError: if post-write integrity check finds a zero-byte file.
        BaseException: re-raises any write-time exception after unlink.
    """
    part = target.with_suffix(target.suffix + tmp_suffix)
    try:
        part.write_text(data)
        if part.stat().st_size == 0:
            raise RuntimeError(
                f"_atomic_write_text: integrity check failed for {target} "
                f"(zero bytes)"
            )
        part.replace(target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _write_triptych_companions(
    method_name: str,
    panels: dict[str, np.ndarray],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write triptych CSV + JSON companions for one BERT method.

    Output files: `{output_dir}/triptych_{method_name}.csv` and
    `{output_dir}/triptych_{method_name}_meta.json`.

    CSV schema (long/tidy): columns {method_name, panel, i, j, raw_value}.
    Full L x L matrices are preserved (upper-tri
    masking is draw-time only).
    """
    csv_path = output_dir / f"triptych_{method_name}.csv"
    # Build CSV text in-memory so the atomic write has a single payload.
    import io
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=["method_name", "panel", "i", "j", "raw_value"],
        lineterminator="\n",
    )
    writer.writeheader()
    for panel_label, mat in panels.items():
        L = mat.shape[0]
        for i in range(L):
            for j in range(L):
                writer.writerow({
                    "method_name": method_name,
                    "panel": panel_label,
                    "i": i,
                    "j": j,
                    "raw_value": float(mat[i, j]),
                })
    _atomic_write_text(csv_path, buf.getvalue(), ".tmp.csv")

    json_path = output_dir / f"triptych_{method_name}_meta.json"
    meta = {
        "plot_type": "triptych",
        "title": f"Triptych heatmap -- {method_name} | MI | DCA",
        "axes": {"xlabel": "Position j", "ylabel": "Position i"},
        "columns": [
            {"name": "method_name", "description": "BERT method identifier",
             "units": "categorical"},
            {"name": "panel", "description": "One of {bert, mi, dca}",
             "units": "categorical"},
            {"name": "i", "description": "Row index (0-based, full LxL)",
             "units": "index"},
            {"name": "j", "description": "Column index (0-based, full LxL)",
             "units": "index"},
            {"name": "raw_value",
             "description": "Raw coupling value (pre-percentile-normalization, "
                            "post-APC for BERT, post-APC for MI, Frobenius for DCA)",
             "units": "dimensionless"},
        ],
        "csv_file": csv_path.name,
        "colorbar_label": "coupling percentile",
        "panels": list(panels.keys()),
    }
    _atomic_write_text(json_path, json.dumps(meta, indent=2), ".tmp.json")

    return csv_path, json_path


def _write_apc_ablation_companions(
    method_name: str,
    pre_apc: np.ndarray,
    post_apc: np.ndarray,
    output_dir: Path,
    *,
    dist_apc: np.ndarray | None = None,
) -> tuple[Path, Path]:
    """Write apc_ablation_{method_name}.csv + _meta.json companions.

    CSV schema (WIDE — test_plot_apc_ablation_pre_post_differ locks this):
        columns {method, i, j, pre_apc, post_apc} (back-compat default)
        columns {method, i, j, pre_apc, post_apc, dist_apc} when ``dist_apc`` is
        provided (distance-stratified APC ablation panel).
    One row per (i, j) cell with the panels side-by-side so the test can assert
    `pre_apc != post_apc` on each row without a panel-pivot.
    """
    if pre_apc.shape != post_apc.shape:
        raise ValueError(
            f"_write_apc_ablation_companions: pre_apc shape {pre_apc.shape} "
            f"differs from post_apc shape {post_apc.shape}"
        )
    if dist_apc is not None and dist_apc.shape != pre_apc.shape:
        raise ValueError(
            f"_write_apc_ablation_companions: dist_apc shape {dist_apc.shape} "
            f"differs from pre_apc shape {pre_apc.shape}"
        )
    L = pre_apc.shape[0]

    csv_path = output_dir / f"apc_ablation_{method_name}.csv"
    import io
    buf = io.StringIO()
    fieldnames = ["method", "i", "j", "pre_apc", "post_apc"]
    if dist_apc is not None:
        fieldnames.append("dist_apc")
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for i in range(L):
        for j in range(L):
            row = {
                "method": method_name,
                "i": i,
                "j": j,
                "pre_apc": float(pre_apc[i, j]),
                "post_apc": float(post_apc[i, j]),
            }
            if dist_apc is not None:
                row["dist_apc"] = float(dist_apc[i, j])
            writer.writerow(row)
    _atomic_write_text(csv_path, buf.getvalue(), ".tmp.csv")

    json_path = output_dir / f"apc_ablation_{method_name}_meta.json"
    columns = [
        {"name": "method", "description": "BERT method identifier",
         "units": "categorical"},
        {"name": "i", "description": "Row index (0-based, full LxL)",
         "units": "index"},
        {"name": "j", "description": "Column index (0-based, full LxL)",
         "units": "index"},
        {"name": "pre_apc", "description": "Averaged coupling value BEFORE APC",
         "units": "dimensionless"},
        {"name": "post_apc", "description": "Averaged coupling value AFTER APC",
         "units": "dimensionless"},
    ]
    panels = ["pre_apc", "post_apc"]
    if dist_apc is not None:
        columns.append({
            "name": "dist_apc",
            "description": "Averaged coupling value AFTER distance-stratified APC",
            "units": "dimensionless",
        })
        panels.append("dist_apc")
    meta = {
        "plot_type": "apc_ablation",
        "title": f"APC ablation -- {method_name} (pre vs post)",
        "axes": {"xlabel": "Position j", "ylabel": "Position i"},
        "columns": columns,
        "csv_file": csv_path.name,
        "colorbar_label": "coupling percentile",
        "panels": panels,
    }
    _atomic_write_text(json_path, json.dumps(meta, indent=2), ".tmp.json")

    return csv_path, json_path


# ---------------------------------------------------------------------------
# Public plot functions
# ---------------------------------------------------------------------------


def plot_triptych(
    averaged_apc: dict[str, np.ndarray],
    mi_matrix: np.ndarray,
    dca_matrix: np.ndarray,
    output_dir: str,
    contacts: Optional[np.ndarray] = None,
    top_k: int | None = None,
    dpi: int = 300,
    *,
    min_sep: int = 1,
) -> list[Path]:
    """One triptych PNG per BERT method [BERT | MI | DCA].

    Per-panel quantile-normalized upper-tri values with shared viridis cmap and
    colorbar labelled "coupling percentile". Hit/miss green/red contact
    overlay on all three panels. Atomic PNG writes.

    Args:
        averaged_apc: dict mapping BERT method name -> [L, L] averaged-APC matrix
            (post-APC).
        mi_matrix: [L, L] MI matrix (already APC'd inside MSABaselines.compute_mi).
        dca_matrix: [L, L] DCA matrix (Frobenius norm, no APC).
        output_dir: Directory for the PNG + CSV + JSON triple (one per method).
        contacts: Optional [N, 2] int array of known (i, j) pairs. When None,
            no overlay. When provided, _hit_miss_overlay renders green/red markers.
        top_k: Top-K for hit/miss classification. None -> resolve per L.
        dpi: PNG resolution. Default 300.
    Returns:
        list[Path] of length 3 * len(averaged_apc) -- [PNG, CSV, JSON] per method.
    Raises:
        ValueError: on shape mismatches or invalid top_k (propagated from
            resolve_top_k / _hit_miss_overlay).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cmap = _JUELICH_SEQ_CMAP.copy()
    cmap.set_bad(color="white")

    written: list[Path] = []
    for method, bert_mat in averaged_apc.items():
        panels = {"bert": bert_mat, "mi": mi_matrix, "dca": dca_matrix}
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
        # len(panels) == 3 so axes is always an ndarray (no scalar-axes fallback needed).
        last_im = None
        for ax, (name, mat) in zip(axes, panels.items()):
            normed = _quantile_normalize_upper_tri(mat)
            last_im = ax.imshow(
                normed, cmap=cmap, vmin=0.0, vmax=1.0,
                aspect="equal", interpolation="nearest",
            )
            title = pretty_method(method) if name == "bert" else pretty_baseline(name)
            ax.set_title(title)
            ax.set_xlabel("Position j")
            if contacts is not None:
                _hit_miss_overlay(ax, mat, contacts, top_k, min_sep=min_sep)
        axes[0].set_ylabel("Position i")
        fig.colorbar(last_im, ax=axes, shrink=0.8, label="coupling percentile")

        png_path = out / f"triptych_{method}.png"
        atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        csv_path, json_path = _write_triptych_companions(method, panels, out)
        written.extend([png_path, csv_path, json_path])

    return written


def plot_apc_ablation(
    averaged: dict[str, np.ndarray],
    averaged_apc: dict[str, np.ndarray],
    output_dir: str,
    methods: list[str] | None = None,
    contacts: Optional[np.ndarray] = None,
    top_k: int | None = None,
    dpi: int = 300,
    *,
    averaged_dist_apc: dict[str, np.ndarray] | None = None,
    min_sep: int = 1,
) -> list[Path]:
    """Pre-APC vs post-APC 2-panel heatmap per BERT method.

    Uses per-panel quantile normalization and shared viridis cmap so the APC
    effect is visible as rank reshuffling rather than magnitude shifts. Hit/miss
    overlay on both panels.

    Args:
        averaged: dict mapping method name -> [L, L] PRE-APC averaged matrix.
            Captured by analyze_family before the APC pass.
        averaged_apc: dict mapping method name -> [L, L] POST-APC averaged matrix.
            Same keys as averaged (asserted inside this function).
        output_dir: Directory for PNG + CSV + JSON triple(s).
        methods: Optional list of method names to render. None -> all keys in
            averaged_apc (default). Explicit ["jsd"] -> one PNG only.
        contacts: Optional known-contacts overlay (same semantics as plot_triptych).
        top_k: Top-K for overlay classification. None -> resolve per L.
        dpi: PNG resolution.
    Returns:
        list[Path] of length 3 * n_methods.
    Raises:
        ValueError: if any requested method is missing from averaged or averaged_apc,
            or if the two dicts have mismatched keys for the intersection.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if set(averaged.keys()) != set(averaged_apc.keys()):
        raise ValueError(
            f"plot_apc_ablation: averaged keys {sorted(averaged.keys())} differ "
            f"from averaged_apc keys {sorted(averaged_apc.keys())}"
        )

    if methods is None:
        methods = list(averaged_apc.keys())   # default = all
    else:
        for m in methods:
            if m not in averaged_apc:
                raise ValueError(
                    f"plot_apc_ablation: requested method {m!r} not in "
                    f"averaged_apc (available: {sorted(averaged_apc.keys())})"
                )

    cmap = _JUELICH_SEQ_CMAP.copy()
    cmap.set_bad(color="white")

    if averaged_dist_apc is not None:
        if set(averaged_dist_apc.keys()) != set(averaged_apc.keys()):
            raise ValueError(
                f"plot_apc_ablation: averaged_dist_apc keys "
                f"{sorted(averaged_dist_apc.keys())} differ from averaged_apc keys "
                f"{sorted(averaged_apc.keys())}"
            )

    written: list[Path] = []
    for method in methods:
        pre = averaged[method]
        post = averaged_apc[method]
        dist = (
            averaged_dist_apc[method] if averaged_dist_apc is not None else None
        )

        n_panels = 3 if dist is not None else 2
        fig, axes = plt.subplots(
            1, n_panels, figsize=(5.5 * n_panels, 5), sharey=True,
        )
        last_im = None
        panels_to_render: list[tuple[str, np.ndarray]] = [
            ("pre_apc", pre), ("post_apc", post),
        ]
        if dist is not None:
            panels_to_render.append(("dist_apc", dist))
        for ax, (label, mat) in zip(axes, panels_to_render):
            normed = _quantile_normalize_upper_tri(mat)
            last_im = ax.imshow(
                normed, cmap=cmap, vmin=0.0, vmax=1.0,
                aspect="equal", interpolation="nearest",
            )
            ax.set_title(f"{pretty_method(method)} -- {label}")
            ax.set_xlabel("Position j")
            if contacts is not None:
                _hit_miss_overlay(ax, mat, contacts, top_k, min_sep=min_sep)
        axes[0].set_ylabel("Position i")
        fig.colorbar(last_im, ax=axes, shrink=0.8, label="coupling percentile")

        png_path = out / f"apc_ablation_{method}.png"
        atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        csv_path, json_path = _write_apc_ablation_companions(
            method, pre, post, out, dist_apc=dist,
        )
        written.extend([png_path, csv_path, json_path])

    return written


# ---------------------------------------------------------------------------
# Private helpers — method_correlation NaN handling
# ---------------------------------------------------------------------------


def _finite_upper_overlap(
    matrices: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Mask each matrix to the INTERSECTION of finite upper-triangle positions.

    NaN defense: averaged_apc values may contain NaN cells (gap columns
    from msa_scoring.average_matrices). spearman_r raises ValueError on any
    non-finite upper-tri cell, so before comparing any pair (m_i, m_j) we must
    restrict BOTH matrices to the same finite upper-tri positions.

    Strategy:
      1. Compute np.triu_indices(L, k=1) once.
      2. Build per-method boolean finite_i = np.isfinite(mat[iu, ju]).
      3. Intersect all finite_i via logical AND -> overlap_mask.
      4. Return matrices where upper-tri positions NOT in overlap_mask are
         set to NaN (lower triangle + diagonal preserved; spearman_r only
         inspects upper-tri so lower/diag do not matter).

    Args:
        matrices: dict method name -> [L, L] coupling matrix. Must be
            non-empty and all matrices must share the same shape.
    Returns:
        Fresh dict with the same keys and shapes; upper-tri cells outside
        the cross-method finite overlap are set to NaN.
    Raises:
        ValueError: empty input or shape mismatch.
    """
    if not matrices:
        raise ValueError("_finite_upper_overlap: matrices must be non-empty")

    shapes = {m: mat.shape for m, mat in matrices.items()}
    first_shape = next(iter(shapes.values()))
    for m, shape in shapes.items():
        if shape != first_shape:
            raise ValueError(
                f"_finite_upper_overlap: matrix {m!r} shape {shape} "
                f"differs from first matrix shape {first_shape}"
            )
    if len(first_shape) != 2 or first_shape[0] != first_shape[1]:
        raise ValueError(
            f"_finite_upper_overlap: matrices must be square 2D; got {first_shape}"
        )

    L = first_shape[0]
    iu, ju = np.triu_indices(L, k=1)
    # Intersection of per-method finite masks over upper-tri cells.
    overlap_mask = np.ones(len(iu), dtype=bool)
    for mat in matrices.values():
        overlap_mask &= np.isfinite(mat[iu, ju])

    # Build masked copies: upper-tri cells outside overlap -> NaN.
    masked: dict[str, np.ndarray] = {}
    drop_mask = ~overlap_mask
    drop_i = iu[drop_mask]
    drop_j = ju[drop_mask]
    for m, mat in matrices.items():
        out = np.array(mat, dtype=np.float64, copy=True)
        out[drop_i, drop_j] = np.nan
        masked[m] = out
    return masked


def _write_method_correlation_companions(
    methods: list[str],
    corr_rows: list[dict],
    n_methods: int,
    warnings: list[dict],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write method_correlation.csv + _meta.json atomically.

    corr_rows: pre-built list of N*N dicts with keys
        {method_i, method_j, spearman_rho}. spearman_rho value is either a
        float (cast to str) or an empty string "" for insufficient-overlap cells.
    warnings: list of {method_i, method_j, reason, n_finite_pairs} dicts from
        the insufficient-overlap audit (may be empty).
    """
    import io

    csv_path = output_dir / "method_correlation.csv"
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=["method_i", "method_j", "spearman_rho"],
        lineterminator="\n",
    )
    writer.writeheader()
    for row in corr_rows:
        writer.writerow(row)
    _atomic_write_text(csv_path, buf.getvalue(), ".tmp.csv")

    json_path = output_dir / "method_correlation_meta.json"
    meta = {
        "plot_type": "method_correlation",
        "title": (
            f"Method-vs-method Spearman rank correlation "
            f"({n_methods}x{n_methods})"
        ),
        "axes": {"xlabel": "Method j", "ylabel": "Method i"},
        "columns": [
            {"name": "method_i", "description": "Row method",
             "units": "categorical"},
            {"name": "method_j", "description": "Column method",
             "units": "categorical"},
            {"name": "spearman_rho",
             "description": ("Spearman rank correlation of upper-triangle "
                             "values over the finite-upper-tri overlap of "
                             "both method matrices; empty string means the "
                             "overlap was too small to compute"),
             "units": "dimensionless"},
        ],
        "csv_file": csv_path.name,
        "n_methods": n_methods,
        "methods": list(methods),
        "warnings": warnings,
    }
    _atomic_write_text(json_path, json.dumps(meta, indent=2), ".tmp.json")

    return csv_path, json_path


def _write_paired_scatter_companions(
    spearman_dict: dict[str, dict[str, list[float]]],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write paired_scatter.csv + _meta.json atomically."""
    import io

    csv_path = output_dir / "paired_scatter.csv"
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=[
            "seq_idx", "method", "spearman_bert_mi", "spearman_bert_dca",
        ],
        lineterminator="\n",
    )
    writer.writeheader()
    for method, baselines_dict in spearman_dict.items():
        mi_vals = baselines_dict["mi"]
        dca_vals = baselines_dict["dca"]
        # Fail loudly on shape mismatch.
        if len(mi_vals) != len(dca_vals):
            raise ValueError(
                f"plot_paired_scatter[{method}]: mi has {len(mi_vals)} "
                f"entries but dca has {len(dca_vals)}"
            )
        for seq_idx, (mi_v, dca_v) in enumerate(zip(mi_vals, dca_vals)):
            writer.writerow({
                "seq_idx": seq_idx,
                "method": method,
                "spearman_bert_mi": float(mi_v),
                "spearman_bert_dca": float(dca_v),
            })
    _atomic_write_text(csv_path, buf.getvalue(), ".tmp.csv")

    json_path = output_dir / "paired_scatter_meta.json"
    meta = {
        "plot_type": "paired_scatter",
        "title": "Per-sequence Spearman: BERT vs MI (x) and BERT vs DCA (y)",
        "axes": {
            "xlabel": "Spearman(BERT, MI)",
            "ylabel": "Spearman(BERT, DCA)",
        },
        "columns": [
            {"name": "seq_idx",
             "description": "MSA sequence index (0-based)",
             "units": "index"},
            {"name": "method",
             "description": "BERT method identifier",
             "units": "categorical"},
            {"name": "spearman_bert_mi",
             "description": "Per-sequence Spearman(BERT_method, MI)",
             "units": "dimensionless"},
            {"name": "spearman_bert_dca",
             "description": "Per-sequence Spearman(BERT_method, DCA)",
             "units": "dimensionless"},
        ],
        "csv_file": csv_path.name,
        "reference_line": "y = x",
    }
    _atomic_write_text(json_path, json.dumps(meta, indent=2), ".tmp.json")

    return csv_path, json_path


# ---------------------------------------------------------------------------
# Public plot functions — method correlation + paired scatter
# ---------------------------------------------------------------------------


def plot_method_correlation(
    averaged_apc: dict[str, np.ndarray],
    output_dir: str,
    dpi: int = 300,
) -> list[Path]:
    """Method-vs-method Spearman rank-correlation heatmap.

    N x N symmetric matrix over ``averaged_apc`` values (N=3 by default:
    logprob / mutation / jsd). Diagonal = 1.0 trivially. Off-diagonal =
    ``spearman_r(averaged_apc[m_i], averaged_apc[m_j])`` restricted to the
    intersection of finite upper-tri positions across ALL method matrices
    (NaN defense).

    Args:
        averaged_apc: dict method name -> [L, L] averaged-APC coupling matrix.
            Keys iterated in insertion order; order determines the axis
            ordering of the rendered heatmap. May contain NaN cells (gap
            columns).
        output_dir: Directory for the PNG + CSV + JSON triple.
        dpi: PNG resolution.
    Returns:
        list[Path] of length 3 -- [method_correlation.png, .csv, _meta.json].
    Raises:
        ValueError: if averaged_apc is empty or matrices have mismatched shapes.
    """
    if not averaged_apc:
        raise ValueError(
            "plot_method_correlation: averaged_apc must be non-empty"
        )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    methods = list(averaged_apc.keys())
    n = len(methods)

    # Mask to cross-method finite-upper-tri overlap BEFORE computing
    # pairwise Spearman. This lets spearman_r's finite-upper-tri contract hold
    # on realistic gap-bearing averaged matrices.
    masked = _finite_upper_overlap(averaged_apc)
    L = next(iter(masked.values())).shape[0]
    iu, ju = np.triu_indices(L, k=1)
    # Count finite overlap pairs once (identical across all methods after mask).
    first_key = next(iter(masked.keys()))
    n_finite_overlap = int(np.isfinite(masked[first_key][iu, ju]).sum())

    corr = np.full((n, n), np.nan, dtype=np.float64)
    corr_rows: list[dict] = []
    warnings: list[dict] = []
    for i, m_i in enumerate(methods):
        for j, m_j in enumerate(methods):
            if i == j:
                corr[i, j] = 1.0
                corr_rows.append({
                    "method_i": m_i,
                    "method_j": m_j,
                    "spearman_rho": float(1.0),
                })
            else:
                # Off-diagonal: compute once for upper i<j, mirror for j<i.
                if i < j:
                    if n_finite_overlap < 3:
                        # Insufficient finite overlap for a meaningful Spearman;
                        # record empty-string sentinel and an audit entry.
                        rho_val: float | None = None
                        warnings.append({
                            "method_i": m_i,
                            "method_j": m_j,
                            "reason": "insufficient finite overlap",
                            "n_finite_pairs": n_finite_overlap,
                        })
                    else:
                        # Restrict to finite overlap before calling spearman_r.
                        # The masked dict guarantees overlap positions are the
                        # SAME across methods, so we can safely compact to a
                        # shared support here.
                        # Use the finite positions from the first method
                        # (identical across all masked matrices by construction).
                        finite_mask_uj = np.isfinite(
                            masked[first_key][iu, ju]
                        )
                        keep_i = iu[finite_mask_uj]
                        keep_j = ju[finite_mask_uj]
                        keep_positions = np.unique(
                            np.concatenate([keep_i, keep_j])
                        )
                        sub_i = masked[m_i][
                            np.ix_(keep_positions, keep_positions)
                        ]
                        sub_j = masked[m_j][
                            np.ix_(keep_positions, keep_positions)
                        ]
                        # After compaction, some (i<j) cells in sub_i/sub_j may
                        # still be NaN if the finite overlap did not include
                        # every pair among keep_positions. Rebuild with finite
                        # enforcement: replace remaining NaN upper-tri cells
                        # with a neutral value is NOT safe; instead, when that
                        # happens fall back to empty-string sentinel.
                        sub_L = sub_i.shape[0]
                        sub_iu, sub_ju = np.triu_indices(sub_L, k=1)
                        if (
                            not np.isfinite(sub_i[sub_iu, sub_ju]).all()
                            or not np.isfinite(sub_j[sub_iu, sub_ju]).all()
                        ):
                            rho_val = None
                            warnings.append({
                                "method_i": m_i,
                                "method_j": m_j,
                                "reason": "insufficient finite overlap",
                                "n_finite_pairs": int(
                                    np.logical_and(
                                        np.isfinite(sub_i[sub_iu, sub_ju]),
                                        np.isfinite(sub_j[sub_iu, sub_ju]),
                                    ).sum()
                                ),
                            })
                        else:
                            rho = spearman_r(
                                sub_i.astype(np.float32, copy=False),
                                sub_j.astype(np.float32, copy=False),
                            )
                            rho_val = float(rho)
                            corr[i, j] = rho_val
                            corr[j, i] = rho_val   # symmetry
                    if rho_val is None:
                        corr_rows.append({
                            "method_i": m_i,
                            "method_j": m_j,
                            "spearman_rho": "",
                        })
                    else:
                        corr_rows.append({
                            "method_i": m_i,
                            "method_j": m_j,
                            "spearman_rho": float(rho_val),
                        })
                else:
                    # j < i — mirror the already-computed upper cell.
                    upper_val = corr[j, i]
                    if np.isnan(upper_val):
                        corr_rows.append({
                            "method_i": m_i,
                            "method_j": m_j,
                            "spearman_rho": "",
                        })
                    else:
                        corr_rows.append({
                            "method_i": m_i,
                            "method_j": m_j,
                            "spearman_rho": float(upper_val),
                        })

    # Render the heatmap. NaN cells (insufficient overlap) render as white.
    cmap = _JUELICH_DIV_CMAP.copy()
    cmap.set_bad(color="white")

    fig, ax = plt.subplots(figsize=(5 + 0.5 * n, 4 + 0.3 * n))
    im = ax.imshow(corr, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="equal")
    ax.set_xticks(range(n))
    ax.set_xticklabels([pretty_method(m) for m in methods], rotation=30, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels([pretty_method(m) for m in methods])
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rho")
    # Annotate each cell with the numeric value (2 decimal places).
    for i in range(n):
        for j in range(n):
            val = corr[i, j]
            if np.isnan(val):
                text = "n/a"
                color = "black"
            else:
                text = f"{val:.2f}"
                color = "white" if abs(val) > 0.5 else "black"
            ax.text(
                j, i, text,
                ha="center", va="center", fontsize=9, color=color,
            )

    png_path = out / "method_correlation.png"
    atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    csv_path, json_path = _write_method_correlation_companions(
        methods, corr_rows, n, warnings, out,
    )
    return [png_path, csv_path, json_path]


def plot_paired_scatter(
    per_seq_metrics: dict[str, dict[str, dict[str, list[float]]]],
    output_dir: str,
    dpi: int = 300,
) -> list[Path]:
    """Per-sequence paired Spearman scatter per method.

    One subplot per BERT method. x = ``per_seq_metrics["spearman_r"][method]["mi"]``
    (Spearman between per-sequence BERT matrix and MI). y = same with "dca".
    Each dot = one MSA sequence. y=x reference line drawn per subplot.

    Zero new computation — reads the per-sequence metrics dict built in pipeline.py.

    Args:
        per_seq_metrics: nested dict [metric][method][baseline] = list[float].
            Only "spearman_r" is read; "topk_overlap" is ignored.
        output_dir: Directory for the PNG + CSV + JSON triple.
        dpi: PNG resolution.
    Returns:
        list[Path] of length 3 -- [paired_scatter.png, .csv, _meta.json].
    Raises:
        KeyError: if per_seq_metrics["spearman_r"] is missing OR any method
            lacks "mi" or "dca" keys.
        ValueError: if per_seq_metrics["spearman_r"] has no methods, or if
            mi + dca lists have different lengths for any method.
    """
    spearman = per_seq_metrics["spearman_r"]
    methods = list(spearman.keys())
    if not methods:
        raise ValueError(
            "plot_paired_scatter: per_seq_metrics['spearman_r'] has no methods"
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        1, len(methods),
        figsize=(5 * len(methods), 5),
        sharex=True, sharey=True,
    )
    # plt.subplots(1, 1) returns scalar Axes.
    if len(methods) == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        xs = spearman[method]["mi"]
        ys = spearman[method]["dca"]
        if len(xs) != len(ys):
            raise ValueError(
                f"plot_paired_scatter[{method}]: mi has {len(xs)} entries "
                f"but dca has {len(ys)}"
            )
        ax.scatter(xs, ys, s=15, alpha=0.6)
        # y=x reference line — always drawn.
        ax.plot([-1.0, 1.0], [-1.0, 1.0], "k--", alpha=0.5, label="y = x")
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_title(pretty_method(method))
        ax.set_xlabel("Spearman(BERT, MI)")
        ax.set_ylabel("Spearman(BERT, DCA)")
        ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    png_path = out / "paired_scatter.png"
    atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    csv_path, json_path = _write_paired_scatter_companions(spearman, out)
    return [png_path, csv_path, json_path]


# ---------------------------------------------------------------------------
# PR/ROC per family with random baseline + optional null overlay
# ---------------------------------------------------------------------------


def _pr_roc_from_matrix(
    matrix: np.ndarray,
    contacts: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute PR + ROC curves from an L x L coupling matrix and known-contacts array.

    Numpy-only implementation (scipy / sklearn are not dependencies).

    Scores = upper-tri matrix values; labels = 1 if (i,j) in canonicalized
    contacts set else 0. NaN scores -> -inf so they sort to the bottom and
    never rank into the top-K (mirrors pipeline._precision_at_k NaN defense).

    Args:
        matrix: [L, L] coupling matrix (averaged-APC for BERT methods;
            compute_mi() result for MI; compute_pseudo_dca() result for DCA).
        contacts: [N, 2] int array of known contact pairs (any order within row).
    Returns:
        Dict with keys "precision", "recall", "tpr", "fpr", "thresholds".
        Each value is a numpy array of length ``n_upper_tri_pairs + 1``
        (prepended (0, 0) origin at threshold=+inf per standard PR/ROC
        formulation).
    """
    L = matrix.shape[0]
    iu, ju = np.triu_indices(L, k=1)
    scores = matrix[iu, ju].astype(np.float64)
    scores = np.where(np.isnan(scores), -np.inf, scores)

    # Canonicalize contacts to i<j BEFORE set construction.
    contact_set: set[tuple[int, int]] = set()
    for c in contacts:
        a, b = int(c[0]), int(c[1])
        if a > b:
            a, b = b, a
        contact_set.add((a, b))
    labels = np.array(
        [(int(i), int(j)) in contact_set for i, j in zip(iu, ju)],
        dtype=bool,
    )

    order = np.argsort(-scores, kind="mergesort")    # descending by score
    labels_sorted = labels[order]
    scores_sorted = scores[order]

    tp_arr = np.cumsum(labels_sorted.astype(np.int64))
    fp_arr = np.cumsum((~labels_sorted).astype(np.int64))
    P = int(labels.sum())
    N = int((~labels).sum())

    # Prepend (0, 0) start at threshold=+inf so PR/ROC start at
    # (precision=1.0, recall=0.0) and (fpr=0.0, tpr=0.0).
    tp = np.concatenate([[0], tp_arr])
    fp = np.concatenate([[0], fp_arr])
    # precision defaults to 1.0 at the (0,0) start where tp+fp==0 (standard
    # PR convention); otherwise tp/(tp+fp).
    precision = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1), 1.0)
    recall = tp / max(P, 1)
    tpr = tp / max(P, 1)
    fpr = fp / max(N, 1)

    # Parallel threshold array: +inf sentinel for the prepended origin,
    # then the descending-sorted scores.
    thresholds = np.concatenate([[np.inf], scores_sorted])

    return {
        "precision": precision,
        "recall": recall,
        "tpr": tpr,
        "fpr": fpr,
        "thresholds": thresholds,
    }


def _write_pr_roc_companions(
    curves_by_method: dict[str, dict[str, np.ndarray]],
    contacts: np.ndarray,
    null_curves_by_method: dict[str, dict[str, np.ndarray]] | None,
    L: int,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write pr_roc.csv + pr_roc_meta.json atomically.

    CSV schema (long/tidy): columns
    ``method, curve_type, threshold_idx, precision_or_tpr, recall_or_fpr, score_threshold``
    where ``curve_type in {"pr", "roc"}``. Method ``"random"`` carries the
    theoretical baseline endpoints (2 PR rows at base_rate, 2 ROC rows along
    the diagonal; score_threshold = nan). Null traces carry method names of
    the shape ``null_{method}``.

    Args:
        curves_by_method: {method_name: _pr_roc_from_matrix(...) result} for
            the real traces (BERT methods + mi + dca).
        contacts: known-contacts array (used only to compute base_rate for
            the random-baseline CSV entry and meta JSON).
        null_curves_by_method: Optional {null_method: curve} for null traces.
            When None or empty, no ``null_{method}`` rows are emitted.
        L: side length of the coupling matrix (for n_upper_tri_pairs).
        output_dir: target directory.
    Returns:
        (csv_path, json_path) tuple of the written artifacts.
    """
    n_upper = L * (L - 1) // 2
    canon_contacts = {
        (int(min(a, b)), int(max(a, b))) for a, b in contacts
    }
    base_rate = len(canon_contacts) / max(n_upper, 1)

    csv_path = output_dir / "pr_roc.csv"
    part = csv_path.with_suffix(csv_path.suffix + ".tmp.csv")
    try:
        with part.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "method",
                    "curve_type",
                    "threshold_idx",
                    "precision_or_tpr",
                    "recall_or_fpr",
                    "score_threshold",
                ],
                lineterminator="\n",
            )
            writer.writeheader()
            # Real traces (BERT methods + MI + DCA).
            for method, curve in curves_by_method.items():
                for idx in range(len(curve["precision"])):
                    thr = curve["thresholds"][idx]
                    thr_out = float(thr) if np.isfinite(thr) else float("inf")
                    writer.writerow({
                        "method": method,
                        "curve_type": "pr",
                        "threshold_idx": idx,
                        "precision_or_tpr": float(curve["precision"][idx]),
                        "recall_or_fpr": float(curve["recall"][idx]),
                        "score_threshold": thr_out,
                    })
                    writer.writerow({
                        "method": method,
                        "curve_type": "roc",
                        "threshold_idx": idx,
                        "precision_or_tpr": float(curve["tpr"][idx]),
                        "recall_or_fpr": float(curve["fpr"][idx]),
                        "score_threshold": thr_out,
                    })
            # Null traces (if any).
            if null_curves_by_method:
                for method, curve in null_curves_by_method.items():
                    null_key = f"null_{method}"
                    for idx in range(len(curve["precision"])):
                        thr = curve["thresholds"][idx]
                        thr_out = float(thr) if np.isfinite(thr) else float("inf")
                        writer.writerow({
                            "method": null_key,
                            "curve_type": "pr",
                            "threshold_idx": idx,
                            "precision_or_tpr": float(curve["precision"][idx]),
                            "recall_or_fpr": float(curve["recall"][idx]),
                            "score_threshold": thr_out,
                        })
                        writer.writerow({
                            "method": null_key,
                            "curve_type": "roc",
                            "threshold_idx": idx,
                            "precision_or_tpr": float(curve["tpr"][idx]),
                            "recall_or_fpr": float(curve["fpr"][idx]),
                            "score_threshold": thr_out,
                        })
            # Random baseline: 2 rows on PR at y=base_rate, 2 rows on
            # ROC along the y=x diagonal. score_threshold = nan.
            for i, recall_x in enumerate([0.0, 1.0]):
                writer.writerow({
                    "method": "random",
                    "curve_type": "pr",
                    "threshold_idx": i,
                    "precision_or_tpr": float(base_rate),
                    "recall_or_fpr": float(recall_x),
                    "score_threshold": float("nan"),
                })
            for i, xy in enumerate([(0.0, 0.0), (1.0, 1.0)]):
                writer.writerow({
                    "method": "random",
                    "curve_type": "roc",
                    "threshold_idx": i,
                    "precision_or_tpr": float(xy[1]),
                    "recall_or_fpr": float(xy[0]),
                    "score_threshold": float("nan"),
                })
        if part.stat().st_size == 0:
            raise RuntimeError(
                f"_write_pr_roc_companions: integrity check failed for {csv_path}"
            )
        part.replace(csv_path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    json_path = output_dir / "pr_roc_meta.json"
    meta = {
        "plot_type": "pr_roc",
        "title": "Precision-Recall and ROC curves per family",
        "axes": {
            "pr": {"xlabel": "Recall", "ylabel": "Precision"},
            "roc": {"xlabel": "FPR", "ylabel": "TPR"},
        },
        "columns": [
            {
                "name": "method",
                "description": (
                    "Trace identifier (BERT method / mi / dca / random / "
                    "null_{method})"
                ),
                "units": "categorical",
            },
            {
                "name": "curve_type",
                "description": "'pr' or 'roc'",
                "units": "categorical",
            },
            {
                "name": "threshold_idx",
                "description": (
                    "Ordered index into the descending-score threshold sweep"
                ),
                "units": "index",
            },
            {
                "name": "precision_or_tpr",
                "description": "Precision (PR) or TPR (ROC)",
                "units": "fraction",
            },
            {
                "name": "recall_or_fpr",
                "description": "Recall (PR) or FPR (ROC)",
                "units": "fraction",
            },
            {
                "name": "score_threshold",
                "description": (
                    "Descending-sorted score at this threshold; nan for the "
                    "random baseline rows"
                ),
                "units": "coupling units",
            },
        ],
        "csv_file": csv_path.name,
        "random_baseline": {
            "base_rate": float(base_rate),
            "description": (
                f"random (base rate = {base_rate:.3f}); PR = horizontal, "
                "ROC = y=x"
            ),
        },
        "null_traces": list((null_curves_by_method or {}).keys()),
    }
    part_j = json_path.with_suffix(json_path.suffix + ".tmp.json")
    try:
        part_j.write_text(json.dumps(meta, indent=2))
        if part_j.stat().st_size == 0:
            raise RuntimeError(
                f"_write_pr_roc_companions: integrity check failed for {json_path}"
            )
        part_j.replace(json_path)
    except BaseException:
        part_j.unlink(missing_ok=True)
        raise

    return csv_path, json_path


def plot_pr_roc(
    averaged_apc: dict[str, np.ndarray],
    mi_matrix: np.ndarray,
    dca_matrix: np.ndarray,
    contacts: np.ndarray,
    output_dir: str,
    null_traces: dict | None = None,
    dpi: int = 300,
) -> list[Path]:
    """PR and ROC curves per family with theoretical random
    baseline and optional shuffled-MSA null overlay.

    One figure, two subplots (PR left, ROC right). Traces: one per BERT
    method in ``averaged_apc``, plus ``mi`` and ``dca``. Random
    baseline is drawn theoretically -- horizontal line at ``y = base_rate``
    on PR, and ``y = x`` diagonal on ROC. When ``null_traces`` is a
    non-None dict with key ``"averaged_apc"``, each BERT method's shuffled
    trace is overlaid on both subplots as a dashed labelled line.

    The null (shuffled) pass itself MUST pass
    ``null_traces=None`` so it does not overlay itself.

    Args:
        averaged_apc: dict BERT method -> [L, L] averaged-APC matrix.
        mi_matrix: [L, L] MI matrix (already APC'd).
        dca_matrix: [L, L] DCA matrix (Frobenius, no APC).
        contacts: [N, 2] int array of known-contact pairs (positives).
        output_dir: Target directory for PNG + CSV + JSON triple.
        null_traces: Optional dict with key ``"averaged_apc"`` mapping BERT
            method names to [L, L] shuffled-pass matrices. When provided,
            each BERT method's null trace is overlaid on both PR and ROC
            subplots as a dashed line labelled
            ``f"null (shuffled MSA): {method}"``. Default None.
        dpi: PNG resolution.
    Returns:
        list[Path] of length 3 -- [pr_roc.png, pr_roc.csv, pr_roc_meta.json].
    Raises:
        ValueError: when ``averaged_apc`` is empty or mi/dca matrices have
            a shape mismatch against the first BERT matrix.
    """
    if not averaged_apc:
        raise ValueError("plot_pr_roc: averaged_apc must be non-empty")
    L = next(iter(averaged_apc.values())).shape[0]
    if mi_matrix.shape != (L, L) or dca_matrix.shape != (L, L):
        raise ValueError(
            f"plot_pr_roc: mi/dca shape mismatch (expected [{L},{L}], "
            f"got mi={mi_matrix.shape}, dca={dca_matrix.shape})"
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Compute real-trace PR/ROC curves (BERT methods + MI + DCA).
    curves_by_method: dict[str, dict[str, np.ndarray]] = {}
    for method, mat in averaged_apc.items():
        curves_by_method[method] = _pr_roc_from_matrix(mat, contacts)
    curves_by_method["mi"] = _pr_roc_from_matrix(mi_matrix, contacts)
    curves_by_method["dca"] = _pr_roc_from_matrix(dca_matrix, contacts)

    # Optional null curves.
    null_curves_by_method: dict[str, dict[str, np.ndarray]] = {}
    if null_traces is not None and "averaged_apc" in null_traces:
        for method, mat in null_traces["averaged_apc"].items():
            null_curves_by_method[method] = _pr_roc_from_matrix(mat, contacts)

    # Base rate for PR random-baseline horizontal line.
    n_upper = L * (L - 1) // 2
    canon_contacts = {(int(min(a, b)), int(max(a, b))) for a, b in contacts}
    base_rate = len(canon_contacts) / max(n_upper, 1)

    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(12, 5))

    # Real traces.
    for method, curve in curves_by_method.items():
        ax_pr.plot(
            curve["recall"], curve["precision"], label=pretty_method(method), linewidth=1.5,
        )
        ax_roc.plot(
            curve["fpr"], curve["tpr"], label=pretty_method(method), linewidth=1.5,
        )
    # Random baseline.
    ax_pr.axhline(
        base_rate, linestyle=":", color="grey", linewidth=1.0,
        label=f"random (base rate = {base_rate:.3f})",
    )
    ax_roc.plot(
        [0.0, 1.0], [0.0, 1.0], linestyle=":", color="grey",
        linewidth=1.0, label="random",
    )
    # Null overlay. Only rendered when null_traces != None.
    for method, curve in null_curves_by_method.items():
        ax_pr.plot(
            curve["recall"], curve["precision"], linestyle="--",
            alpha=0.5, linewidth=1.0,
            label=f"null (shuffled MSA): {pretty_method(method)}",
        )
        ax_roc.plot(
            curve["fpr"], curve["tpr"], linestyle="--",
            alpha=0.5, linewidth=1.0,
            label=f"null (shuffled MSA): {pretty_method(method)}",
        )

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("PR")
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_roc.set_xlabel("FPR")
    ax_roc.set_ylabel("TPR")
    ax_roc.set_title("ROC")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    # 7+ traces per subplot -- compact legend at corner.
    ax_pr.legend(fontsize=7, loc="upper right")
    ax_roc.legend(fontsize=7, loc="lower right")
    fig.tight_layout()

    png_path = out / "pr_roc.png"
    atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    csv_path, json_path = _write_pr_roc_companions(
        curves_by_method, contacts, null_curves_by_method or None, L, out,
    )
    return [png_path, csv_path, json_path]


# ---------------------------------------------------------------------------
# Distance-stratified Precision@K (short / medium / long)
# ---------------------------------------------------------------------------


def _band_mask(L: int, lo: int, hi: int | None) -> np.ndarray:
    """Boolean [L, L] mask over upper-triangle pairs (i<j) where |i-j| in [lo, hi].

    Band semantics: short = [6, 11], medium = [12, 23], long = [24, None).
    Inclusive bounds on both sides; hi=None means unbounded upper.

    The returned mask is [L, L] (not 1-D): indexable via
    ``mask[triu_i, triu_j]`` so callers that already carry
    ``np.triu_indices(L, k=1)`` can select the band without re-enumerating.
    Lower-triangle + diagonal cells are always False — only upper-triangle
    cells in the requested band are True.

    Args:
        L: alignment length.
        lo: inclusive lower bound on |i - j|.
        hi: inclusive upper bound on |i - j|, or None for unbounded.
    Returns:
        [L, L] boolean array; True only at upper-tri (i < j) cells whose
        separation j - i falls inside the requested band.
    """
    mask = np.zeros((L, L), dtype=bool)
    iu, ju = np.triu_indices(L, k=1)
    sep = ju - iu
    in_band = sep >= lo
    if hi is not None:
        in_band &= sep <= hi
    mask[iu[in_band], ju[in_band]] = True
    return mask


def _band_precision_at_k(
    matrix: np.ndarray,
    contacts: np.ndarray,
    lo: int,
    hi: int | None,
) -> tuple[float | None, int, int]:
    """Per-band precision@K. Returns (precision or None, k, n_band_pairs).

    K per band = min(L, n_band_pairs) via resolve_top_k. When the
    band is empty (n_band_pairs == 0) returns (None, 0, 0) — the caller
    renders the "no pairs in band" annotation instead of a bar.

    NaN scores are replaced with -inf so they sort to the bottom and never
    enter the top-K (mirrors pipeline._precision_at_k + _pr_roc_from_matrix).

    Args:
        matrix: [L, L] coupling matrix for one method.
        contacts: [N, 2] known contact pairs (any per-row order).
        lo: inclusive lower bound on |i - j|.
        hi: inclusive upper bound on |i - j|, or None for unbounded.
    Returns:
        (precision, k, n_band_pairs) tuple. `precision` is None iff
        n_band_pairs == 0.
    """
    L = matrix.shape[0]
    iu, ju = np.triu_indices(L, k=1)
    band_mask_2d = _band_mask(L, lo, hi)
    in_band = band_mask_2d[iu, ju]
    iu_b = iu[in_band]
    ju_b = ju[in_band]
    n_band_pairs = int(len(iu_b))
    if n_band_pairs == 0:
        return (None, 0, 0)
    vals = matrix[iu_b, ju_b].astype(np.float64)
    vals = np.where(np.isnan(vals), -np.inf, vals)
    k = resolve_top_k(n_band_pairs, None, default_length=L)
    contact_set: set[tuple[int, int]] = set()
    for c in contacts:
        a, b = int(c[0]), int(c[1])
        if a > b:
            a, b = b, a
        contact_set.add((a, b))
    top = np.argsort(vals)[-k:]
    hits = sum(
        1 for p in top
        if (int(iu_b[p]), int(ju_b[p])) in contact_set
    )
    return (float(hits) / float(k), k, n_band_pairs)


def _write_precision_stratified_companions(
    rows: list[dict],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write precision_stratified.csv + _meta.json atomically.

    Args:
        rows: list of dicts with keys
            {band, method, precision_at_k, k, n_band_pairs}. Empty-band rows
            have precision_at_k = "" (empty string, CSV-friendly), k=0,
            n_band_pairs=0.
        output_dir: target directory (created by caller).
    Returns:
        (csv_path, json_path) tuple.
    """
    csv_path = output_dir / "precision_stratified.csv"
    part = csv_path.with_suffix(csv_path.suffix + ".tmp.csv")
    try:
        with part.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["band", "method", "precision_at_k", "k", "n_band_pairs"],
                lineterminator="\n",
            )
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        if part.stat().st_size == 0:
            raise RuntimeError(
                f"_write_precision_stratified_companions: integrity check failed "
                f"for {csv_path}"
            )
        part.replace(csv_path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    json_path = output_dir / "precision_stratified_meta.json"
    meta = {
        "plot_type": "precision_stratified",
        "title": "Distance-stratified Precision@K (short / medium / long) × methods",
        "axes": {"xlabel": "Method", "ylabel": "Precision@K"},
        "columns": [
            {"name": "band", "description": "One of {short, medium, long}",
             "units": "categorical"},
            {"name": "method", "description": "BERT method / mi / dca",
             "units": "categorical"},
            {"name": "precision_at_k",
             "description": "Precision@K within the band; empty string for empty bands",
             "units": "fraction"},
            {"name": "k",
             "description": "Resolved top-K for the band (min(L, n_band_pairs))",
             "units": "count"},
            {"name": "n_band_pairs",
             "description": "Upper-tri pair count in the band; 0 -> empty band annotation",
             "units": "count"},
        ],
        "csv_file": csv_path.name,
        "bands": [
            {"name": name, "lo": lo, "hi": hi}
            for name, lo, hi in _BANDS
        ],
    }
    part_j = json_path.with_suffix(json_path.suffix + ".tmp.json")
    try:
        part_j.write_text(json.dumps(meta, indent=2))
        if part_j.stat().st_size == 0:
            raise RuntimeError(
                f"_write_precision_stratified_companions: integrity check failed "
                f"for {json_path}"
            )
        part_j.replace(json_path)
    except BaseException:
        part_j.unlink(missing_ok=True)
        raise

    return csv_path, json_path


def plot_precision_stratified(
    averaged_apc: dict[str, np.ndarray],
    mi_matrix: np.ndarray,
    dca_matrix: np.ndarray,
    contacts: np.ndarray,
    output_dir: str,
    top_k: int | None = None,   # accepted for signature consistency; band-specific K is used
    dpi: int = 300,
) -> list[Path]:
    """Distance-stratified Precision@K bars per family.

    Three subpanels side-by-side: short (|i-j| in [6, 11]), medium ([12, 23]),
    long (>= 24). Each subpanel renders grouped bars across the full method
    universe (BERT methods + mi + dca). Per-band K is always
    min(L, n_band_pairs); the ``top_k`` kwarg is accepted for
    signature consistency with the other per-family plots but IGNORED inside this
    function — band-specific K is the only sound interpretation.

    Empty bands (n_band_pairs == 0, e.g. short alignments where
    |i-j| >= 6 is impossible) render a "no pairs in band" annotation instead
    of bars. This is a legitimate-zero rendering choice, NOT a silent
    error swallow: contacts-TSV parsing and matrix integrity errors still
    propagate from their respective call sites.

    Args:
        averaged_apc: dict BERT method -> [L, L] averaged-APC matrix.
        mi_matrix: [L, L] MI matrix.
        dca_matrix: [L, L] DCA matrix.
        contacts: [N, 2] known contacts.
        output_dir: target directory.
        top_k: accepted for API consistency; ignored.
        dpi: PNG resolution.
    Returns:
        [PNG, CSV, JSON] path triple.
    Raises:
        ValueError: if averaged_apc is empty.
    """
    if not averaged_apc:
        raise ValueError("plot_precision_stratified: averaged_apc must be non-empty")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    methods_all = list(averaged_apc.keys()) + ["mi", "dca"]
    matrices_all = {**averaged_apc, "mi": mi_matrix, "dca": dca_matrix}

    # Compute per-band per-method precision. Rows list built BEFORE any figure I/O.
    rows: list[dict] = []
    per_band: dict[str, dict[str, float | None]] = {}
    per_band_info: dict[str, tuple[int, int]] = {}   # band -> (k, n_band_pairs) — same across methods
    for band_name, lo, hi in _BANDS:
        per_band[band_name] = {}
        for method, mat in matrices_all.items():
            prec, k, n_band = _band_precision_at_k(mat, contacts, lo, hi)
            per_band[band_name][method] = prec
            per_band_info[band_name] = (k, n_band)
            rows.append({
                "band": band_name,
                "method": method,
                "precision_at_k": "" if prec is None else f"{prec:.6f}",
                "k": k,
                "n_band_pairs": n_band,
            })

    # Render figure: 1 row × 3 columns of grouped bars.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    x_positions = np.arange(len(methods_all))
    for ax, (band_name, lo, hi) in zip(axes, _BANDS):
        _k, n_band = per_band_info[band_name]
        title_suffix = f", <={hi})" if hi is not None else ")"
        if n_band == 0:
            # Empty band.
            ax.text(
                0.5, 0.5, "no pairs in band",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=11, style="italic",
            )
            ax.set_title(f"{band_name} (|i-j|>={lo}" + title_suffix)
            ax.set_xticks([])
            ax.set_ylim(0, 1.0)
            continue
        heights = [per_band[band_name][m] for m in methods_all]
        ax.bar(x_positions, heights, width=0.7)
        ax.set_title(f"{band_name} (|i-j|>={lo}" + title_suffix)
        ax.set_xticks(x_positions)
        ax.set_xticklabels([pretty_method(m) for m in methods_all], rotation=30, ha="right")
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("Precision@K (K=min(L, n_band_pairs))")
    fig.tight_layout()

    png_path = out / "precision_stratified.png"
    atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    csv_path, json_path = _write_precision_stratified_companions(rows, out)
    return [png_path, csv_path, json_path]


# ---------------------------------------------------------------------------
# Calibration / reliability diagram
# ---------------------------------------------------------------------------


def _calibration_curve(
    matrix: np.ndarray,
    contacts: np.ndarray,
    n_bins: int,
) -> dict[str, np.ndarray]:
    """Equal-count quantile bins on rank-normalized upper-tri scores.

    NaN upper-tri cells are excluded from ranking AND from contact
    labels so gap columns do not pollute the calibration curve.

    When the number of finite upper-triangle pairs (N_finite) is
    LESS than the requested ``n_bins`` (sparse matrix / small family / heavy
    gap columns), ``n_bins`` is CLAMPED to ``N_finite`` and a one-time stderr
    warning is emitted via ``warnings.warn`` with the exact substrings
    ``'calibration: requested n_bins='``, ``'exceeds finite pair count'``, and
    ``'reducing to'``. The returned arrays are length ``N_finite`` (not the
    original request). This is a legitimate fallback, NOT a silent error
    swallow — the reduced-granularity curve is still numerically correct.

    Args:
        matrix: [L, L] coupling matrix.
        contacts: [N, 2] known-contact pairs (order within row arbitrary).
        n_bins: number of equal-count bins. Must be >= 2 or ValueError.
    Returns:
        dict with keys ``{"mean_rank", "empirical_rate", "bin_sizes"}`` —
        each np.ndarray of length ``n_bins`` (possibly clamped, see above).
    Raises:
        ValueError: if n_bins < 2 (message contains 'n_bins' and '>= 2').
        ValueError: if the clamped n_bins would still be < 2 (fewer than 2
            finite upper-tri pairs — binning is undefined).
    """
    if n_bins < 2:
        raise ValueError(
            f"_calibration_curve: n_bins must be >= 2 (got {n_bins})"
        )
    L = matrix.shape[0]
    iu, ju = np.triu_indices(L, k=1)
    vals = matrix[iu, ju].astype(np.float64)
    finite = np.isfinite(vals)
    vals = vals[finite]
    iu = iu[finite]
    ju = ju[finite]
    n = len(vals)
    # Clamp-and-warn instead of raise on n < n_bins.
    if n < n_bins:
        import warnings as _warnings
        _warnings.warn(
            f"calibration: requested n_bins={n_bins} exceeds finite pair count "
            f"{n}; reducing to {n}",
            stacklevel=2,
        )
        n_bins = n
    if n_bins < 2:
        # After clamping, N_finite must still be >= 2 for a well-defined curve.
        raise ValueError(
            f"_calibration_curve: only {n} finite upper-tri pairs; need at "
            f"least 2 for equal-count binning"
        )

    # Rank-normalize to [0, 1] (same transform as triptych).
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n)
    ranks /= max(n - 1, 1)

    # Upper-tri contact labels (canonicalize i < j).
    contact_set: set[tuple[int, int]] = set()
    for c in contacts:
        a, b = int(c[0]), int(c[1])
        if a > b:
            a, b = b, a
        contact_set.add((a, b))
    labels = np.array(
        [(int(i), int(j)) in contact_set for i, j in zip(iu, ju)],
        dtype=bool,
    )

    # Equal-count bins via np.array_split. np.array_split distributes
    # any remainder across the first (n % n_bins) bins so the total always
    # sums to n.
    rank_order = np.argsort(ranks, kind="mergesort")
    splits = np.array_split(rank_order, n_bins)
    mean_rank = np.array([ranks[s].mean() for s in splits])
    empirical_rate = np.array([labels[s].mean() for s in splits])
    bin_sizes = np.array([len(s) for s in splits])
    return {
        "mean_rank": mean_rank,
        "empirical_rate": empirical_rate,
        "bin_sizes": bin_sizes,
    }


def _write_calibration_companions(
    curves_by_method: dict[str, dict[str, np.ndarray]],
    n_bins: int,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write calibration.csv + _meta.json atomically.

    Args:
        curves_by_method: dict method -> dict {mean_rank, empirical_rate,
            bin_sizes}. Rows emitted in method-iteration order then bin_idx.
        n_bins: requested n_bins (recorded in meta JSON; may differ from the
            per-method bin count on n_bins clamp).
        output_dir: target directory (created by caller).
    Returns:
        (csv_path, json_path) tuple.
    """
    csv_path = output_dir / "calibration.csv"
    part = csv_path.with_suffix(csv_path.suffix + ".tmp.csv")
    try:
        with part.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["method", "bin_idx", "mean_rank", "empirical_rate", "bin_size"],
                lineterminator="\n",
            )
            writer.writeheader()
            for method, curve in curves_by_method.items():
                for idx in range(len(curve["mean_rank"])):
                    writer.writerow({
                        "method": method,
                        "bin_idx": idx,
                        "mean_rank": float(curve["mean_rank"][idx]),
                        "empirical_rate": float(curve["empirical_rate"][idx]),
                        "bin_size": int(curve["bin_sizes"][idx]),
                    })
        if part.stat().st_size == 0:
            raise RuntimeError(
                f"_write_calibration_companions: integrity check failed for {csv_path}"
            )
        part.replace(csv_path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    json_path = output_dir / "calibration_meta.json"
    meta = {
        "plot_type": "calibration",
        "title": "Calibration / reliability diagram per family",
        "axes": {
            "xlabel": "Coupling percentile (mean rank in bin)",
            "ylabel": "Empirical contact rate",
        },
        "columns": [
            {"name": "method", "description": "BERT method / mi / dca",
             "units": "categorical"},
            {"name": "bin_idx",
             "description": "Bin index (0-based, ascending rank)",
             "units": "index"},
            {"name": "mean_rank",
             "description": "Mean rank-normalized score in bin",
             "units": "percentile"},
            {"name": "empirical_rate",
             "description": "Fraction of upper-tri pairs in bin that are contacts",
             "units": "fraction"},
            {"name": "bin_size", "description": "Number of pairs in bin",
             "units": "count"},
        ],
        "csv_file": csv_path.name,
        "n_bins": n_bins,
    }
    part_j = json_path.with_suffix(json_path.suffix + ".tmp.json")
    try:
        part_j.write_text(json.dumps(meta, indent=2))
        if part_j.stat().st_size == 0:
            raise RuntimeError(
                f"_write_calibration_companions: integrity check failed for {json_path}"
            )
        part_j.replace(json_path)
    except BaseException:
        part_j.unlink(missing_ok=True)
        raise

    return csv_path, json_path


def plot_calibration(
    averaged_apc: dict[str, np.ndarray],
    mi_matrix: np.ndarray,
    dca_matrix: np.ndarray,
    contacts: np.ndarray,
    output_dir: str,
    n_bins: int = 10,
    dpi: int = 300,
) -> list[Path]:
    """Calibration / reliability diagram per family.

    Per method: rank-normalize upper-tri values to [0, 1], split into n_bins
    equal-count bins via ``np.array_split``, plot bin-mean-rank (x) vs
    empirical contact rate (y). Ideal calibration is y = x (drawn as a
    reference line).

    Args:
        averaged_apc: dict BERT method -> [L, L] averaged-APC matrix.
        mi_matrix: [L, L] MI matrix.
        dca_matrix: [L, L] DCA matrix.
        contacts: [N, 2] known contacts.
        output_dir: target directory.
        n_bins: number of equal-count bins (default 10). Must be >= 2
            (parser.error at CLI layer; helper raises ValueError).
        dpi: PNG resolution.
    Returns:
        [PNG, CSV, JSON] path triple.
    Raises:
        ValueError: if averaged_apc is empty, or if n_bins < 2
            (bubbled up from _calibration_curve).
    """
    if not averaged_apc:
        raise ValueError("plot_calibration: averaged_apc must be non-empty")
    if n_bins < 2:
        raise ValueError(
            f"plot_calibration: n_bins must be >= 2 (got {n_bins})"
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    methods_all = list(averaged_apc.keys()) + ["mi", "dca"]
    matrices_all = {**averaged_apc, "mi": mi_matrix, "dca": dca_matrix}

    curves_by_method: dict[str, dict[str, np.ndarray]] = {}
    for method, mat in matrices_all.items():
        curves_by_method[method] = _calibration_curve(mat, contacts, n_bins)

    fig, ax = plt.subplots(figsize=(7, 6))
    for method, curve in curves_by_method.items():
        ax.plot(
            curve["mean_rank"], curve["empirical_rate"],
            marker="o", markersize=4, label=pretty_method(method),
        )
    # y=x ideal calibration reference.
    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", alpha=0.5, label="ideal (y=x)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Coupling percentile (mean rank in bin)")
    ax.set_ylabel("Empirical contact rate")
    ax.set_title(f"Calibration diagram (n_bins={n_bins})")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()

    png_path = out / "calibration.png"
    atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    csv_path, json_path = _write_calibration_companions(curves_by_method, n_bins, out)
    return [png_path, csv_path, json_path]


# ---------------------------------------------------------------------------
# plot_attention_per_layer -- per-layer attention coupling vs MSA baselines.
# ---------------------------------------------------------------------------


def plot_attention_per_layer(
    attention_apc: dict,
    mi_matrix: np.ndarray,
    dca_matrix: np.ndarray,
    output_dir,
    *,
    dpi: int = 300,
    sample_size_requested: Optional[int] = None,
    n_samples_used: Optional[int] = None,
    npz_file: str = "attention_couplings.npz",
) -> list:
    """Per-layer max-Spearman-across-heads vs MI/DCA mechanism plot.

    Renders ``attention_per_layer.png`` with 2 traces:
        - trace "vs_mi": for each layer ell, the max over heads of
          ``spearman_r(attention_apc[(ell, h)], mi_matrix)``.
        - trace "vs_dca": same but vs ``dca_matrix``.
    x = layer index (0..n_layers-1); y = max Spearman; single subplot.

    Companion CSV (long/tidy) ``attention_per_layer.csv``:
        ``layer,head,baseline,spearman_r``
    with one row per ``(layer, head, baseline)`` triple -- fully reconstructable
    so a downstream notebook can re-derive max/mean/median/quantile across heads
    without re-running the pipeline.

    Companion ``attention_per_layer_meta.json`` keys:
        plot_type, n_layers, n_heads, n_samples_used, sample_size_requested,
        apc_applied, aggregation, npz_file.
    The "aggregation" string is a tripwire: any future change
    to the symmetrize/aggregate logic in attention.py MUST also update this
    constant string AND its corresponding test
    (``test_attention_aggregation_string_tripwire``).

    Spearman computation goes through ``_finite_upper_overlap`` per
    (layer, head) to compact the attention/MI/DCA matrices to their cross-method
    finite upper-tri support BEFORE calling ``spearman_r`` (which raises on any
    non-finite cell). This handles the gap-position NaNs that
    ``msa_scoring.average_matrices`` and ``compute_attention_couplings`` write.

    Args:
        attention_apc: dict[(layer_idx, head_idx) -> [L_msa, L_msa] float32]
            from compute_attention_couplings. Post-APC, NaN at gaps.
        mi_matrix: [L_msa, L_msa] float32 (already APC-corrected).
        dca_matrix: [L_msa, L_msa] float32 (uncorrected Frobenius norm).
        output_dir: directory to write the 3 artifacts (atomically).
        dpi: matplotlib savefig DPI (default 300).
        sample_size_requested: forwarded into _meta.json (the user-supplied
            ``--attention-sample-size`` value; pre-clamp). When None, _meta.json
            stores null.
        n_samples_used: forwarded into _meta.json (post-clamp actual N).
            When None, _meta.json stores null.
        npz_file: forwarded into _meta.json["npz_file"] for traceability.

    Returns:
        list[Path]: [output_dir / "attention_per_layer.png",
                     output_dir / "attention_per_layer.csv",
                     output_dir / "attention_per_layer_meta.json"]

    Raises:
        ValueError: if ``attention_apc`` is empty, has non-tuple keys, or has
            non-square / shape-mismatched matrices.
    """
    import io

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not attention_apc:
        raise ValueError("plot_attention_per_layer: attention_apc dict is empty")

    keys = list(attention_apc.keys())
    if not all(isinstance(k, tuple) and len(k) == 2 for k in keys):
        raise ValueError(
            f"plot_attention_per_layer: attention_apc keys must be (layer, head) "
            f"tuples; got {[type(k).__name__ for k in keys[:3]]}"
        )

    layers = sorted({l for (l, h) in keys})
    heads_per_layer = {l: sorted({h for (ll, h) in keys if ll == l}) for l in layers}
    n_layers = len(layers)
    n_heads = max(len(hs) for hs in heads_per_layer.values())

    # Build CSV rows long/tidy: layer, head, baseline, spearman_r.
    # Use _finite_upper_overlap per (layer, head) to compact the
    # attention/MI/DCA matrices to their cross-method finite upper-tri support
    # BEFORE calling spearman_r (which raises on any non-finite cell). Mirrors
    # plot_method_correlation usage of the same helper.
    rows: list[tuple] = []  # (layer, head, baseline, spearman_r)
    spearman_grid: dict[tuple[int, int, str], float] = {}
    for (l, h) in sorted(keys):
        A = attention_apc[(l, h)]
        compact = _finite_upper_overlap({"A": A, "mi": mi_matrix, "dca": dca_matrix})
        try:
            rho_mi = float(spearman_r(compact["A"], compact["mi"]))
        except ValueError:
            rho_mi = float("nan")
        try:
            rho_dca = float(spearman_r(compact["A"], compact["dca"]))
        except ValueError:
            rho_dca = float("nan")
        spearman_grid[(l, h, "mi")] = rho_mi
        spearman_grid[(l, h, "dca")] = rho_dca
        rows.append((l, h, "mi", rho_mi))
        rows.append((l, h, "dca", rho_dca))

    # Trace data: max across heads per layer per baseline.
    trace_mi: list[float] = []
    trace_dca: list[float] = []
    for l in layers:
        rho_mi_per_head = [
            spearman_grid[(l, h, "mi")] for h in heads_per_layer[l]
            if not np.isnan(spearman_grid[(l, h, "mi")])
        ]
        rho_dca_per_head = [
            spearman_grid[(l, h, "dca")] for h in heads_per_layer[l]
            if not np.isnan(spearman_grid[(l, h, "dca")])
        ]
        trace_mi.append(max(rho_mi_per_head) if rho_mi_per_head else float("nan"))
        trace_dca.append(max(rho_dca_per_head) if rho_dca_per_head else float("nan"))

    # --- PNG ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(layers, trace_mi, marker="o", linestyle="-", label="vs MI", color=_JUELICH_BLUE_1)
    ax.plot(layers, trace_dca, marker="s", linestyle="-", label="vs DCA", color=_JUELICH_APRICOT)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("max Spearman across heads")
    ax.set_title("Per-layer attention coupling vs MSA baselines (max across heads)")
    ax.set_xticks(layers)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    png_path = output_dir / "attention_per_layer.png"
    atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # --- CSV ---
    csv_path = output_dir / "attention_per_layer.csv"
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("layer", "head", "baseline", "spearman_r"))
    for layer, head, baseline, rho in rows:
        # Empty string for NaN to keep CSV float-coercion clean (same
        # convention as precision_stratified empty-band rows).
        rho_str = "" if np.isnan(rho) else f"{rho:.6f}"
        writer.writerow((layer, head, baseline, rho_str))
    _atomic_write_text(csv_path, buf.getvalue(), tmp_suffix=".tmp.csv")

    # --- _meta.json ---
    # Tripwire -- DO NOT change the "aggregation" string without
    # also updating attention.py's symmetrize+nanmean steps AND the
    # corresponding test_attention_aggregation_string_tripwire test.
    meta = {
        "plot_type": "attention_per_layer",
        "n_layers": n_layers,
        "n_heads": n_heads,
        # n_samples_used and sample_size_requested are forwarded by the
        # caller (pipeline.py Stage 6.6). Default to None
        # when called directly (e.g., from unit tests with hand-rolled
        # attention_apc dicts).
        "n_samples_used": n_samples_used,
        "sample_size_requested": sample_size_requested,
        "apc_applied": True,
        "aggregation": "abs_aij_plus_abs_aji_then_nanmean_over_seqs",
        "npz_file": npz_file,
        # Additional keys to support downstream readers.
        "n_traces": 2,
        "traces": ["vs_mi", "vs_dca"],
        "axes": {"xlabel": "Layer index", "ylabel": "max Spearman across heads"},
        "columns": ["layer", "head", "baseline", "spearman_r"],
        "csv_file": "attention_per_layer.csv",
    }
    meta_path = output_dir / "attention_per_layer_meta.json"
    _atomic_write_text(
        meta_path, json.dumps(meta, indent=2, sort_keys=True), tmp_suffix=".tmp.json",
    )

    return [png_path, csv_path, meta_path]


# ---------------------------------------------------------------------------
# Shuffled-FASTA writer for the CLI dual-pass orchestrator.
# ---------------------------------------------------------------------------


def _write_shuffled_fasta(src_fasta, dst_fasta, seed: int):
    """Write a column-permuted copy of an aligned FASTA.

    Applied BEFORE BERT scoring AND MSA baselines -- destroys
    co-occurrence uniformly so the downstream shuffled pass has a shared
    floor for every method. Deterministic via
    ``np.random.default_rng(seed).permutation(L)``:
    same seed -> byte-identical output across invocations.

    Args:
        src_fasta: source aligned FASTA path (``Path | str``).
        dst_fasta: destination path for the shuffled copy (``Path | str``).
            Parent directory is created if it does not exist.
        seed: integer seed for ``np.random.default_rng``.
    Returns:
        ``Path(dst_fasta)`` on success.
    Raises:
        ValueError: if source sequences are not equal length (bubbled from
            ``parse_aligned_fasta``) or if the header/sequence count
            mismatches after re-reading the source for headers.
    """
    from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta

    src_fasta = Path(src_fasta)
    dst_fasta = Path(dst_fasta)

    sequences = parse_aligned_fasta(src_fasta)
    L = len(sequences[0])
    # Re-parse source for headers (parse_aligned_fasta drops them).
    headers: list[str] = []
    with src_fasta.open() as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                headers.append(line[1:])
    if len(headers) != len(sequences):
        raise ValueError(
            f"_write_shuffled_fasta: header/sequence count mismatch "
            f"({len(headers)} headers vs {len(sequences)} sequences) in {src_fasta}"
        )

    perm = np.random.default_rng(seed).permutation(L)
    shuffled = ["".join(s[p] for p in perm) for s in sequences]

    dst_fasta.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write -- same .tmp.<ext> + BaseException cleanup template as
    # the other writers in this module.
    part = dst_fasta.with_suffix(dst_fasta.suffix + ".tmp.fasta")
    try:
        with part.open("w") as f:
            for h, s in zip(headers, shuffled):
                f.write(f">{h}\n{s}\n")
        if part.stat().st_size == 0:
            raise RuntimeError(
                f"_write_shuffled_fasta: integrity check failed for {dst_fasta}"
            )
        part.replace(dst_fasta)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


# =============================================================================
# Accuracy vs MARS-distance scatter
# =============================================================================


def plot_accuracy_vs_similarity(
    per_seq_metrics: dict,
    mars_distances: "np.ndarray",
    output_dir: "Path | str",
    *,
    dpi: int = 300,
) -> "list[Path]":
    """Scatter plot of per-sequence accuracy vs MARS distance.

    Returns [PNG, CSV, _meta.json] paths.

    Layout: 2-subplot figure (1 row x 2 cols, sharex). Left subplot = spearman_r
    vs MARS distance. Right subplot = topk_overlap vs MARS distance. One trace per
    method present in per_seq_metrics[metric].keys() (auto-pickup of ensemble
    via dict iteration — no fixed method list enforced
    here so the function adapts to fixtures with fewer methods).

    Each trace gets a numpy.polyfit OLS regression line when n_seqs >= 3
    (aggregate_plots._ols_fit reused via function-local import).

    Companion CSV (long/tidy schema):
        sequence_idx, method, metric, value, distance_to_nearest_mars_seq

    The plotted y and CSV value = mean(mi, dca) per sequence
    — documented in _meta.json as y_aggregation.

    _meta.json fields (sort_keys=True for byte-determinism):
        n_msa_seqs, n_methods, regression_kind, methods, y_aggregation

    Args:
        per_seq_metrics: nested dict[metric][method][baseline] = list[float].
            Must contain keys "spearman_r" and "topk_overlap".
        mars_distances: [n_msa_seqs] float64 array in [0.0, 1.0] — distance of
            each MSA sequence to its nearest MARS training sequence (Jaccard, k=15).
        output_dir: Directory where outputs are written (created if missing).
        dpi: PNG resolution in dots per inch (default 300).

    Returns:
        [png_path, csv_path, meta_path] — 3 Paths (PNG + CSV + _meta.json).

    Raises:
        ValueError: If required metric keys are missing or per-method array
            lengths do not match mars_distances.size.
    """
    # Function-local imports (matplotlib-isolation contract).
    # These imports must NOT appear at module top — keeping them here ensures
    # `import nucleicbert.coevolution` (login-node) does NOT pull matplotlib.
    import csv as _csv
    import io as _io
    import json as _json

    import matplotlib.pyplot as plt

    from nucleicbert.coevolution._atomic import atomic_save_figure
    from nucleicbert.coevolution.aggregate_plots import _ols_fit
    # _METHOD_ORDER intentionally NOT imported here — we iterate dict keys so
    # the function adapts automatically when some methods are absent from the
    # fixture (e.g. test fixtures that omit epistasis).

    # ------------------------------------------------------------------
    # 1. Input validation
    # ------------------------------------------------------------------
    if not isinstance(mars_distances, np.ndarray):
        mars_distances = np.asarray(mars_distances, dtype=np.float64)
    else:
        mars_distances = mars_distances.astype(np.float64, copy=False)

    for required_metric in ("spearman_r", "topk_overlap"):
        if required_metric not in per_seq_metrics:
            raise ValueError(
                f"plot_accuracy_vs_similarity: per_seq_metrics is missing required "
                f"key '{required_metric}'. Found keys: {list(per_seq_metrics.keys())}"
            )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_msa_seqs = int(mars_distances.size)

    # ------------------------------------------------------------------
    # 2. Build figure: 2 subplots, 1 row x 2 cols, sharex.
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)

    csv_rows: list[dict] = []

    for ax_idx, metric in enumerate(("spearman_r", "topk_overlap")):
        ax = axes[ax_idx]
        methods_in_metric = list(per_seq_metrics[metric].keys())

        for method in methods_in_metric:
            baselines_dict = per_seq_metrics[metric][method]
            ys_mi = np.asarray(baselines_dict.get("mi", []), dtype=np.float64)
            ys_dca = np.asarray(baselines_dict.get("dca", []), dtype=np.float64)

            if ys_mi.size == 0 and ys_dca.size == 0:
                # No baseline data for this method — skip silently.
                continue

            # Validate that both baseline arrays match n_msa_seqs (length
            # invariant: per-sequence arrays must equal mars_distances.size).
            if ys_mi.size != n_msa_seqs or ys_dca.size != n_msa_seqs:
                raise ValueError(
                    f"plot_accuracy_vs_similarity: per_seq_metrics[{metric!r}][{method!r}] "
                    f"length mismatch (mi={ys_mi.size}, dca={ys_dca.size}, "
                    f"mars_distances.size={n_msa_seqs}); all must equal n_msa_seqs."
                )

            # Pool MI + DCA per sequence via mean to reduce noise from
            # baseline choice.
            ys = (ys_mi + ys_dca) / 2.0

            ax.scatter(mars_distances, ys, s=20, alpha=0.6, label=pretty_method(method))

            # OLS regression line — gated at n_seqs >= 3 (reuses aggregate_plots._ols_fit).
            if n_msa_seqs >= 3:
                slope, intercept, _r2 = _ols_fit(mars_distances, ys)
                xs_line = np.linspace(mars_distances.min(), mars_distances.max(), 50)
                ax.plot(xs_line, slope * xs_line + intercept, lw=1.5)

            # Accumulate long/tidy CSV rows — one row per (seq, method, metric).
            for seq_idx, (x_dist, y_mean) in enumerate(zip(mars_distances, ys)):
                csv_rows.append({
                    "sequence_idx": seq_idx,
                    "method": method,
                    "metric": metric,
                    "value": float(y_mean),
                    "distance_to_nearest_mars_seq": float(x_dist),
                })

        ax.set_xlabel("distance_to_nearest_mars_seq (Jaccard, k=15)")
        ax.set_ylabel(metric)
        ax.legend()
        ax.set_xlim(0.0, 1.0)

    fig.tight_layout()

    # ------------------------------------------------------------------
    # 3. Atomic save PNG via shared helper.
    # ------------------------------------------------------------------
    png_path = output_dir / "accuracy_vs_similarity.png"
    atomic_save_figure(fig, png_path, dpi=dpi)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Build and atomically write companion CSV (long/tidy schema).
    # ------------------------------------------------------------------
    buf = _io.StringIO()
    fieldnames = [
        "sequence_idx",
        "method",
        "metric",
        "value",
        "distance_to_nearest_mars_seq",
    ]
    writer = _csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in csv_rows:
        writer.writerow(row)
    csv_path = output_dir / "accuracy_vs_similarity.csv"
    _atomic_write_text(csv_path, buf.getvalue(), tmp_suffix=".tmp.csv")

    # ------------------------------------------------------------------
    # 5. Build and atomically write _meta.json.
    # sort_keys=True for byte-determinism.
    # ------------------------------------------------------------------
    n_methods_actual = len({row["method"] for row in csv_rows})
    methods_list = sorted({row["method"] for row in csv_rows})
    meta: dict = {
        "n_msa_seqs": int(n_msa_seqs),
        "n_methods": int(n_methods_actual),
        "regression_kind": "polyfit_degree_1",
        "methods": methods_list,
        "y_aggregation": "mean_of_mi_and_dca",
    }
    meta_path = output_dir / "accuracy_vs_similarity_meta.json"
    _atomic_write_text(
        meta_path,
        _json.dumps(meta, sort_keys=True, indent=2),
        tmp_suffix=".tmp.json",
    )

    return [png_path, csv_path, meta_path]
    return dst_fasta
