"""Tier-level publication plots aggregated across families.

Pure-function module with lazy-matplotlib discipline:
#! NO module-level matplotlib import. Every `plot_*` function imports
#  matplotlib function-locally (inside its own body) so that simply
#  importing `aggregate_plots` does NOT pull matplotlib into sys.modules.
#  numpy stays at module top -- the rule is matplotlib-specific.
#! Module is also registered in nucleicbert.coevolution._LAZY_SYMBOLS so
#  `import nucleicbert.coevolution` on the login node does not transitively
#  import this module at all.
#! Every fig.savefig() goes through atomic_save_figure.
#! Every fig.savefig() is followed by plt.close(fig).
#! Companion CSV + _meta.json written alongside every PNG.
#! Plot functions iterate _METHOD_ORDER / _BASELINE_ORDER (not dict keys) for
#  byte-identical determinism (immune to hash randomization).

Plots:
    plot_spearman_boxplot   -- method-major grouped boxplot
    plot_precision_heatmap  -- [method x family] heatmap
    plot_meff_scatter       -- spearman_r vs log10(M_eff)

All three read _aggregate/*.csv data surface written by aggregate.py
build_aggregate_summary and build_precision_summary.
Plots do NOT re-walk visualization_summary.json -- CSV-driven only.

Shared private helpers (_read_summary_csv, _write_companion_csv,
_write_companion_meta) are STDLIB + numpy only -- they do NOT import
matplotlib, preserving the option for future non-matplotlib callers
(e.g. programmatic CSV/meta generation for export tooling).
"""
from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from nucleicbert.coevolution._atomic import atomic_save_figure
from nucleicbert.coevolution.aggregate import (
    _METHOD_ORDER,
    _BASELINE_ORDER,
    _METRIC_ORDER,
    _CSV_HEADER as _SUMMARY_HEADER,
    _PRECISION_HEADER,
    pretty_baseline,
    pretty_method,
)
from nucleicbert.coevolution.visualization_extras import _atomic_write_text


__all__ = [
    "plot_spearman_boxplot",
    "plot_precision_heatmap",
    "plot_meff_scatter",
]


# Method-major grouping uses the first three entries of _METHOD_ORDER
# (epistasis is opt-in per family; included only when rows exist for it).
# The boxplot is specified for "BERT methods x baselines" = 3 x 2 = 6 boxes
# in the default pipeline configuration.
_BERT_METHODS: tuple[str, ...] = ("logprob", "mutation", "jsd")

# FZ Jülich corporate palette (figure style consistency with the NucleicBERT
# manuscript). Hex codes from FZJ Corporate Design.
_JUELICH_BLUE_1 = "#023d6b"      # primary deep navy
_JUELICH_BLUE_2 = "#adbde3"      # primary light blue
_JUELICH_APRICOT = "#fab45a"
_JUELICH_RASPBERRY = "#eb5f73"
_JUELICH_GRASS_GREEN = "#b9d25f"

# Baseline colors for grouped-box patches.
_BASELINE_COLORS: dict[str, str] = {
    "mi":  _JUELICH_BLUE_1,
    "dca": _JUELICH_APRICOT,
}


# ---------------------------------------------------------------------------
# Shared private helpers (NO matplotlib imports in these)
# ---------------------------------------------------------------------------


def _read_summary_csv(summary_path: Path) -> list[dict]:
    """Load _aggregate/summary.csv with header lock.

    Crash-loud on schema drift: raises ValueError if the header does not
    match ``aggregate._CSV_HEADER``. Raises FileNotFoundError if
    ``summary_path`` does not exist.

    Stdlib (csv) only; no matplotlib.
    """
    if not summary_path.exists():
        raise FileNotFoundError(
            f"aggregate plot requires {summary_path} but it does not exist "
            f"(build_aggregate_summary must run first)"
        )
    with summary_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(_SUMMARY_HEADER):
            raise ValueError(
                f"summary.csv header mismatch: expected {list(_SUMMARY_HEADER)}, "
                f"got {reader.fieldnames}"
            )
        return list(reader)


def _write_companion_csv(
    target: Path,
    fieldnames: list[str],
    rows: list[dict],
) -> None:
    """Write a long/tidy companion CSV atomically via _atomic_write_text.

    Common companion writer for all three plots; uses lineterminator="\\n"
    for byte-identical cross-platform output.

    Stdlib (csv + io) only; no matplotlib.
    """
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    _atomic_write_text(target, buf.getvalue(), ".tmp.csv")


def _write_companion_meta(target: Path, meta: dict) -> None:
    """Write a _meta.json companion atomically via _atomic_write_text.

    indent=2 + sort_keys=True for byte-identical output across runs
    (hash-randomization defense).

    Stdlib (json) only; no matplotlib.
    """
    # sort_keys=True is the deterministic-key-order guarantee: a dict
    # populated via iteration order from _METHOD_ORDER is already ordered,
    # but nested dicts (e.g. axes) also need this guard.
    _atomic_write_text(target, json.dumps(meta, indent=2, sort_keys=True), ".tmp.json")


# ---------------------------------------------------------------------------
# Method-major grouped boxplot of spearman_r across families
# ---------------------------------------------------------------------------


def plot_spearman_boxplot(
    output_dir: "Path | str", *, dpi: int = 300,
) -> list[Path]:
    """Method-major grouped boxplot of cross-family Spearman r.

    Reads ``{output_dir}/_aggregate/summary.csv``; writes
    ``spearman_boxplot.png`` + ``spearman_boxplot.csv`` + ``spearman_boxplot_meta.json``
    into the same directory. Returns a list [png_path, csv_path, meta_path].

    Figure shape:
        Outer ticks: method (logprob, mutation, jsd) from aggregate._METHOD_ORDER.
        Inner paired boxes: baseline (mi, dca) from aggregate._BASELINE_ORDER.
        Y axis: Spearman r across families. N boxes = 3 methods x 2 baselines = 6.

    Companion CSV is RICHER than the figure -- both spearman_r AND
    topk_overlap rows are written, enabling downstream notebook re-plotting.

    1-family degenerate: the boxplot still renders (single dot per
    box, no IQR / whiskers meaningfully drawn); _meta.json reports
    ``n_families_rendered: 1``.

    matplotlib imports are function-local below -- NOT at module top.

    Raises:
        FileNotFoundError: summary.csv missing.
        ValueError: summary.csv schema drift.
    """
    # matplotlib imports live INSIDE this function body, not at module top.
    # This preserves lazy-matplotlib discipline --
    # `import nucleicbert.coevolution.aggregate_plots` alone must not pull
    # matplotlib into sys.modules (test_aggregate_plots_module_is_torch_free
    # asserts this via subprocess).
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    output_dir = Path(output_dir)
    agg_dir = output_dir / "_aggregate"
    summary_path = agg_dir / "summary.csv"
    rows = _read_summary_csv(summary_path)

    # Collect spearman_r values per (method, baseline) and harvest CSV rows
    # (including topk_overlap) in a single pass -- deterministic row order
    # via sorted(families).
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    all_csv_rows: list[dict] = []
    families: set[str] = set()
    for row in rows:
        families.add(row["family"])
        if row["method"] not in _METHOD_ORDER:
            continue
        if row["baseline"] not in _BASELINE_ORDER:
            continue
        if row["metric"] not in _METRIC_ORDER:
            continue
        all_csv_rows.append({
            "family":   row["family"],
            "method":   row["method"],
            "baseline": row["baseline"],
            "metric":   row["metric"],
            "mean":     row["mean"],
            "std":      row["std"],
        })
        if row["metric"] == "spearman_r":
            grouped[(row["method"], row["baseline"])].append(float(row["mean"]))

    # Sort CSV rows deterministically by (family, method, baseline, metric) --
    # _METHOD_ORDER + _BASELINE_ORDER + _METRIC_ORDER rank dicts for tie-break.
    method_rank = {m: i for i, m in enumerate(_METHOD_ORDER)}
    baseline_rank = {b: i for i, b in enumerate(_BASELINE_ORDER)}
    metric_rank = {m: i for i, m in enumerate(_METRIC_ORDER)}
    all_csv_rows.sort(key=lambda r: (
        r["family"],
        method_rank.get(r["method"], len(_METHOD_ORDER)),
        baseline_rank.get(r["baseline"], len(_BASELINE_ORDER)),
        metric_rank.get(r["metric"], len(_METRIC_ORDER)),
    ))

    # Methods actually present in the summary (drop epistasis if absent).
    methods = [m for m in _BERT_METHODS if any((m, b) in grouped for b in _BASELINE_ORDER)]
    n_families = len(families)

    # --- Render figure ---
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.35
    for b_idx, baseline in enumerate(_BASELINE_ORDER):
        offsets = np.arange(len(methods)) + (b_idx - 0.5) * width
        box_data = [grouped[(m, baseline)] for m in methods]
        # manage_ticks=False so inner loop does not
        # overwrite the method-major xticks we set after the loop.
        bp = ax.boxplot(
            box_data,
            positions=offsets,
            widths=width * 0.9,
            patch_artist=True,
            manage_ticks=False,
            boxprops=dict(facecolor=_BASELINE_COLORS[baseline]),
            medianprops=dict(color="black"),
        )
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([pretty_method(m) for m in methods], rotation=15)
    ax.set_ylabel("Spearman r (across families)")
    ax.set_xlabel("method")
    ax.set_title("Cross-family Spearman r by (method, baseline)")
    if n_families == 1:
        ax.text(
            0.5, 0.95, "n_families=1",
            ha="center", va="top",
            transform=ax.transAxes,
        )
    # Legend -- build from proxy patches so it works even if one baseline
    # had no rows. mpatches is imported at the top of this function body.
    legend_handles = [
        mpatches.Patch(color=_BASELINE_COLORS[b], label=pretty_baseline(b))
        for b in _BASELINE_ORDER
    ]
    ax.legend(handles=legend_handles, loc="lower left")

    png_path = agg_dir / "spearman_boxplot.png"
    atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # --- Companion CSV (both metrics) ---
    csv_path = agg_dir / "spearman_boxplot.csv"
    _write_companion_csv(
        csv_path,
        fieldnames=["family", "method", "baseline", "metric", "mean", "std"],
        rows=all_csv_rows,
    )

    # --- Companion _meta.json ---
    meta_path = agg_dir / "spearman_boxplot_meta.json"
    meta = {
        "plot_type": "spearman_boxplot",
        "title": "Cross-family Spearman r boxplot (method-major grouping)",
        "axes": {"xlabel": "method", "ylabel": "Spearman r"},
        "columns": [
            {"name": "family",   "description": "Rfam accession"},
            {"name": "method",   "description": "BERT method (logprob/mutation/jsd/epistasis)"},
            {"name": "baseline", "description": "MSA baseline (mi/dca)"},
            {"name": "metric",   "description": "spearman_r | topk_overlap"},
            {"name": "mean",     "description": "Per-family mean of metric"},
            {"name": "std",      "description": "Per-family std of metric"},
        ],
        "csv_file": csv_path.name,
        "n_families_rendered": n_families,
    }
    _write_companion_meta(meta_path, meta)

    return [png_path, csv_path, meta_path]


# ---------------------------------------------------------------------------
# spearman_r vs log10(M_eff) scatter with per-method OLS
# ---------------------------------------------------------------------------


# Per-method colors for scatter encoding (FZ Jülich corporate palette).
_METHOD_COLORS: dict[str, str] = {
    "logprob":   _JUELICH_BLUE_1,
    "mutation":  _JUELICH_APRICOT,
    "jsd":       _JUELICH_GRASS_GREEN,
    "epistasis": _JUELICH_RASPBERRY,
}


def _ols_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return (slope, intercept, r_squared) via numpy.polyfit(degree=1).

    Caller MUST ensure ``len(x) >= 3`` (regression suppression
    gate). Zero y-variance (all families tied at same spearman_r) is a
    degenerate case: ss_tot = 0 -> R² undefined (0/0). Return NaN R²
    and let the caller decide whether to display.

    numpy only; no matplotlib import -- so
    `from nucleicbert.coevolution.aggregate_plots import _ols_fit` stays
    matplotlib-free.
    """
    coeffs = np.polyfit(x, y, 1)
    slope = float(coeffs[0])
    intercept = float(coeffs[1])
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    y_mean = float(np.mean(y))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    if ss_tot == 0.0:
        return slope, intercept, float("nan")
    return slope, intercept, 1.0 - ss_res / ss_tot


def plot_meff_scatter(
    output_dir: "Path | str", *, dpi: int = 300,
) -> list[Path]:
    """spearman_r vs log10(M_eff) scatter with per-method OLS lines.

    Reads ``{output_dir}/_aggregate/summary.csv``; writes
    ``meff_scatter.png`` + ``.csv`` + ``_meta.json``.

    Figure shape:
        Two subplots side-by-side, sharey=True.
        Left subplot:  Y = spearman_r (vs MI baseline), X = log10(M_eff).
        Right subplot: Y = spearman_r (vs DCA baseline), X = log10(M_eff).
        One dot per (family, method) pair; colored by method.
        Per-method OLS regression line drawn when n_families_for_method >= 3
        Below that, dots render but no line; legend annotates
        "regression suppressed (n=N)" per method.

    Companion CSV schema:
        family,method,baseline,m_eff,spearman_r_mean,spearman_r_std,n_sequences

    matplotlib imports are function-local below -- NOT at module top.

    Raises:
        FileNotFoundError: summary.csv missing.
        ValueError: summary.csv schema drift.
    """
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    agg_dir = output_dir / "_aggregate"
    rows = _read_summary_csv(agg_dir / "summary.csv")

    points: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    csv_rows: list[dict] = []
    families: set[str] = set()
    csv_seen: set[tuple[str, str, str]] = set()
    for row in rows:
        families.add(row["family"])
        if row["method"] not in _METHOD_ORDER:
            continue
        if row["baseline"] not in _BASELINE_ORDER:
            continue
        if row["metric"] == "spearman_r":
            try:
                m_eff = float(row["m_eff"])
                s_r = float(row["mean"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"summary.csv row has non-numeric m_eff or mean: "
                    f"{row!r}"
                ) from exc
            # Defensive: M_eff > 0 for log10. MSABaselines._M_eff >= 1.0 in practice.
            if m_eff > 0.0 and np.isfinite(s_r):
                points[(row["method"], row["baseline"])].append((m_eff, s_r))
                key = (row["family"], row["method"], row["baseline"])
                if key not in csv_seen:
                    csv_seen.add(key)
                    csv_rows.append({
                        "family":           row["family"],
                        "method":           row["method"],
                        "baseline":         row["baseline"],
                        "m_eff":            row["m_eff"],
                        "spearman_r_mean":  row["mean"],
                        "spearman_r_std":   row["std"],
                        "n_sequences":      row["n_sequences"],
                    })

    method_rank = {m: i for i, m in enumerate(_METHOD_ORDER)}
    baseline_rank = {b: i for i, b in enumerate(_BASELINE_ORDER)}
    csv_rows.sort(key=lambda r: (
        r["family"],
        method_rank.get(r["method"], len(_METHOD_ORDER)),
        baseline_rank.get(r["baseline"], len(_BASELINE_ORDER)),
    ))

    n_families = len(families)
    methods_present = [
        m for m in _METHOD_ORDER
        if any((m, b) in points for b in _BASELINE_ORDER)
    ]

    # --- Render figure ---
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(14, 6))
    any_regression_drawn = False
    regression_by_subplot: dict[str, dict[str, dict]] = {"mi": {}, "dca": {}}

    for ax, baseline in zip(axes, _BASELINE_ORDER):
        ax.set_title(f"spearman_r vs log10(M_eff) -- baseline={pretty_baseline(baseline)}")
        ax.set_xlabel("log10(M_eff)")
        if baseline == _BASELINE_ORDER[0]:
            ax.set_ylabel("Spearman r")

        for method in methods_present:
            pts = points.get((method, baseline), [])
            if not pts:
                continue
            pts_sorted = sorted(pts, key=lambda p: p[0])
            m_eff_arr = np.array([p[0] for p in pts_sorted], dtype=np.float64)
            s_r_arr = np.array([p[1] for p in pts_sorted], dtype=np.float64)
            x_log = np.log10(m_eff_arr)

            color = _METHOD_COLORS.get(method, "#7f7f7f")
            ax.scatter(x_log, s_r_arr, c=color, s=40, edgecolors="black",
                       linewidths=0.5, label=None)

            n = len(x_log)
            if n >= 3:
                slope, intercept, r2 = _ols_fit(x_log, s_r_arr)
                xs_line = np.linspace(x_log.min(), x_log.max(), 50)
                ax.plot(
                    xs_line, slope * xs_line + intercept,
                    c=color, linewidth=1.5,
                    label=f"{pretty_method(method)} (slope={slope:.3f}, R^2={r2:.2f})",
                )
                any_regression_drawn = True
                regression_by_subplot[baseline][method] = {
                    "slope":     slope,
                    "intercept": intercept,
                    "r_squared": r2,
                    "n":         n,
                }
            else:
                ax.plot([], [], c=color,
                        label=f"{pretty_method(method)} (n={n}, regression suppressed)")
                regression_by_subplot[baseline][method] = {
                    "slope":     None,
                    "intercept": None,
                    "r_squared": None,
                    "n":         n,
                }

        ax.legend(loc="best", fontsize=8)

    fig.suptitle("Spearman r vs log10(M_eff) -- per-method OLS", fontsize=12)

    png_path = agg_dir / "meff_scatter.png"
    atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # --- Companion CSV ---
    csv_path = agg_dir / "meff_scatter.csv"
    _write_companion_csv(
        csv_path,
        fieldnames=[
            "family", "method", "baseline", "m_eff",
            "spearman_r_mean", "spearman_r_std", "n_sequences",
        ],
        rows=csv_rows,
    )

    # --- Companion _meta.json ---
    # NaN-safe serialization: polyfit r_squared may be NaN.
    # json.dumps renders NaN as literal 'NaN' which is NOT valid JSON.
    # Replace NaN/inf with None for strict-JSON.
    for bl, by_method in regression_by_subplot.items():
        for m_key, stats in by_method.items():
            r2v = stats.get("r_squared")
            if isinstance(r2v, float) and not np.isfinite(r2v):
                stats["r_squared"] = None

    # Flat per-method view (contract: tests look up `regression_per_method[method]`
    # with literal "slope" + "r_squared" keys). Use MI subplot as canonical;
    # fall back to DCA when MI lacks the method.
    regression_per_method: dict[str, dict] = {}
    for method in methods_present:
        for baseline in _BASELINE_ORDER:
            stats = regression_by_subplot.get(baseline, {}).get(method)
            if stats is not None:
                regression_per_method[method] = stats
                break

    meta_path = agg_dir / "meff_scatter_meta.json"
    meta = {
        "plot_type": "meff_scatter",
        "title": "Spearman r vs log10(M_eff) scatter",
        "axes": {"xlabel": "log10(M_eff)", "ylabel": "Spearman r"},
        "columns": [
            {"name": "family",           "description": "Rfam accession"},
            {"name": "method",           "description": "BERT method"},
            {"name": "baseline",         "description": "MSA baseline (mi/dca)"},
            {"name": "m_eff",            "description": "Effective number of sequences (MSABaselines._M_eff)"},
            {"name": "spearman_r_mean",  "description": "Per-family mean Spearman r"},
            {"name": "spearman_r_std",   "description": "Per-family std of Spearman r"},
            {"name": "n_sequences",      "description": "Number of filtered sequences (n_seqs_filtered)"},
        ],
        "csv_file": csv_path.name,
        "n_families_rendered": n_families,
        "regression_applied": any_regression_drawn,
        "regression_per_method": regression_per_method,
        "regression_by_subplot": regression_by_subplot,
    }
    _write_companion_meta(meta_path, meta)

    return [png_path, csv_path, meta_path]


# ---------------------------------------------------------------------------
# [method x family] Precision@K heatmap
# ---------------------------------------------------------------------------


def _read_precision_csv(precision_path: Path) -> list[dict]:
    """Load _aggregate/precision.csv with header lock.

    Header-only files (zero data rows) return []. FileNotFoundError is
    raised loudly -- build_precision_summary always writes
    at least a header row, so missing precision.csv means the walker
    never ran.

    Stdlib (csv) only; no matplotlib.
    """
    if not precision_path.exists():
        raise FileNotFoundError(
            f"plot_precision_heatmap requires {precision_path} but it does "
            f"not exist (build_precision_summary must run first)"
        )
    with precision_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(_PRECISION_HEADER):
            raise ValueError(
                f"precision.csv header mismatch: expected "
                f"{list(_PRECISION_HEADER)}, got {reader.fieldnames}"
            )
        return list(reader)


def plot_precision_heatmap(
    output_dir: "Path | str", *, dpi: int = 300,
) -> list[Path]:
    """[method x family] Precision@K heatmap with NaN cells for
    missing families.

    Reads ``{output_dir}/_aggregate/precision.csv`` and
    ``_aggregate/summary.csv`` (provides the family axis so
    families without precision_at_k still appear as NaN columns).

    Short-circuit: when precision.csv has zero data rows across
    ALL families (no family in the tier has contacts), NO PNG is emitted.
    A stderr log is written and the companion CSV + _meta.json ARE still
    written (header-only CSV + meta flagging ``short_circuited: true``).

    Figure shape:
        Y axis: method (from aggregate._METHOD_ORDER, intersected with
                rows actually present -- usually logprob/mutation/jsd, no epistasis).
        X axis: family (from summary.csv -- alphabetically sorted; stable
                across tier runs).
        Cell:   Precision@K in [0, 1]; NaN cells = lightgrey with 'n/a' text.
        Colormap: viridis (sequential, 0-1); cmap.set_bad("lightgrey").

    matplotlib imports are function-local below -- NOT at module top.

    Returns: [png_path, csv_path, meta_path] when PNG emitted;
             [csv_path, meta_path] when short-circuited.

    Raises:
        FileNotFoundError: precision.csv OR summary.csv missing.
        ValueError: schema drift in either CSV.
    """
    # Function-local matplotlib import (mirrors
    # plot_spearman_boxplot discipline). The short-circuit branch below does
    # NOT render a figure, but we still import matplotlib unconditionally at
    # the top of the function for code clarity -- the short-circuit path
    # returns BEFORE any plt.* call, so matplotlib is still only meaningfully
    # used inside this function's rendering branch.
    import sys as _sys
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    agg_dir = output_dir / "_aggregate"

    # Family axis: from summary.csv (alphabetical iteration, includes families
    # without precision_at_k so stable axis across tier runs). Method axis:
    # from _METHOD_ORDER intersected with methods appearing in precision.csv.
    summary_rows = _read_summary_csv(agg_dir / "summary.csv")
    precision_rows = _read_precision_csv(agg_dir / "precision.csv")

    # Deterministic family list (sorted alphabetically).
    families = sorted({row["family"] for row in summary_rows})
    n_families = len(families)

    # Short-circuit BEFORE any rendering work.
    if len(precision_rows) == 0:
        _sys.stderr.write(
            "No families have precision_at_k; skipping "
            "precision_heatmap\n"
        )
        csv_path = agg_dir / "precision_heatmap.csv"
        _write_companion_csv(
            csv_path,
            fieldnames=["family", "method", "precision_at_k"],
            rows=[],
        )
        meta_path = agg_dir / "precision_heatmap_meta.json"
        meta = {
            "plot_type": "precision_heatmap",
            "title": "Precision@K heatmap (short-circuited)",
            "axes": {"xlabel": "family", "ylabel": "method"},
            "columns": [
                {"name": "family", "description": "Rfam accession"},
                {"name": "method", "description": "BERT method"},
                {"name": "precision_at_k", "description": "Precision@K in [0,1], or empty if N/A"},
            ],
            "csv_file": csv_path.name,
            "n_families_rendered": n_families,
            "n_families_with_data": 0,
            "short_circuited": True,
        }
        _write_companion_meta(meta_path, meta)
        return [csv_path, meta_path]

    # Methods present in precision.csv (drop epistasis if absent).
    methods = [
        m for m in _METHOD_ORDER
        if any(r["method"] == m for r in precision_rows)
    ]
    n_methods = len(methods)

    # Lookup: (method, family) -> precision_at_k.
    precision_lookup: dict[tuple[str, str], float] = {}
    for r in precision_rows:
        precision_lookup[(r["method"], r["family"])] = float(r["precision_at_k"])

    # Build [n_methods x n_families] grid (row-major: grid[i, j] where
    # i=method index, j=family index). NaN for missing cells.
    grid = np.full((n_methods, n_families), np.nan, dtype=np.float64)
    for i, method in enumerate(methods):
        for j, family in enumerate(families):
            if (method, family) in precision_lookup:
                grid[i, j] = precision_lookup[(method, family)]

    # --- Render figure ---
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "juelich_blues", ["#ffffff", _JUELICH_BLUE_2, _JUELICH_BLUE_1]
    )
    cmap.set_bad(color="lightgrey")

    fig_width = max(8, n_families * 0.6 + 3)
    fig, ax = plt.subplots(figsize=(fig_width, max(3, n_methods * 0.8)))
    im = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(n_families))
    ax.set_xticklabels(families, rotation=30, ha="right")
    ax.set_yticks(range(n_methods))
    ax.set_yticklabels([pretty_method(m) for m in methods])
    ax.set_xlabel("family")
    ax.set_ylabel("method")
    ax.set_title("Precision@K by method x family")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Precision@K")

    # Inline text annotation -- "n/a" for NaN cells, numeric
    # f"{val:.2f}" otherwise.
    for i in range(n_methods):
        for j in range(n_families):
            val = grid[i, j]
            if np.isnan(val):
                text = "n/a"
                color = "black"
            else:
                text = f"{val:.2f}"
                # Cmap goes white (low) -> deep navy (high), so invert text color.
                color = "white" if val >= 0.5 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=9, color=color)

    png_path = agg_dir / "precision_heatmap.png"
    atomic_save_figure(fig, png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # --- Companion CSV (long/tidy, includes NaN rows) ---
    csv_rows: list[dict] = []
    for method in methods:
        for family in families:
            val = precision_lookup.get((method, family))
            csv_rows.append({
                "family":          family,
                "method":          method,
                "precision_at_k":  "n/a" if val is None else f"{val:.6f}",
            })
    csv_path = agg_dir / "precision_heatmap.csv"
    _write_companion_csv(
        csv_path,
        fieldnames=["family", "method", "precision_at_k"],
        rows=csv_rows,
    )

    # --- Companion _meta.json ---
    n_families_with_data = len({fam for (_m, fam) in precision_lookup.keys()})
    meta_path = agg_dir / "precision_heatmap_meta.json"
    meta = {
        "plot_type": "precision_heatmap",
        "title": "Precision@K heatmap (method x family)",
        "axes": {"xlabel": "family", "ylabel": "method"},
        "columns": [
            {"name": "family", "description": "Rfam accession"},
            {"name": "method", "description": "BERT method (logprob/mutation/jsd/epistasis)"},
            {"name": "precision_at_k", "description": "Precision@K in [0,1] or 'n/a' if family lacks contacts"},
        ],
        "csv_file": csv_path.name,
        "n_families_rendered": n_families,
        "n_families_with_data": n_families_with_data,
        "short_circuited": False,
    }
    _write_companion_meta(meta_path, meta)

    return [png_path, csv_path, meta_path]
