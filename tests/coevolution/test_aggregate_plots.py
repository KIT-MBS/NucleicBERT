"""Tests for the cross-family aggregate plots.

Covers:
    plot_spearman_boxplot
    plot_precision_heatmap
    plot_meff_scatter
    _LAZY_SYMBOLS wiring

Hand-rolled multi-family summary.csv / precision.csv fixtures cover the n>=3
regression path that tier=small cannot exercise (small tier has 1 family).
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest


# ----- Fixture helpers — hand-rolled multi-family CSV fixtures -----

_SUMMARY_HEADER = (
    "family", "method", "baseline", "metric",
    "mean", "std",
    "n_sequences_raw", "n_sequences", "msa_length", "m_eff",
)
_PRECISION_HEADER = ("family", "method", "precision_at_k", "k", "n_contacts")
_METHODS = ("logprob", "mutation", "jsd")
_BASELINES = ("mi", "dca")
_METRICS = ("spearman_r", "topk_overlap")


def _write_summary_csv_fixture(
    output_dir: Path,
    families: list[tuple[str, float, float, int]],
) -> Path:
    """Write a synthetic _aggregate/summary.csv with N families.

    Args:
        families: list of (accession, spearman_r_mean, topk_overlap_mean, m_eff) tuples.
    Returns:
        Path to the written summary.csv (inside _aggregate/).
    """
    agg = output_dir / "_aggregate"
    agg.mkdir(parents=True, exist_ok=True)
    csv_path = agg / "summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(_SUMMARY_HEADER)
        for acc, s_r, t_o, m_eff in families:
            for method in _METHODS:
                for baseline in _BASELINES:
                    # spearman_r row
                    w.writerow((acc, method, baseline, "spearman_r",
                                f"{s_r:.6f}", "0.050000",
                                "100", "50", "70", f"{m_eff:.6f}"))
                    # topk_overlap row
                    w.writerow((acc, method, baseline, "topk_overlap",
                                f"{t_o:.6f}", "0.050000",
                                "100", "50", "70", f"{m_eff:.6f}"))
    return csv_path


def _write_precision_csv_fixture(
    output_dir: Path,
    rows: list[tuple[str, str, float, int, int]],
) -> Path:
    """Write _aggregate/precision.csv with explicit rows.

    Args:
        rows: list of (family, method, precision_at_k, k, n_contacts) tuples.
    """
    agg = output_dir / "_aggregate"
    agg.mkdir(parents=True, exist_ok=True)
    csv_path = agg / "precision.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(_PRECISION_HEADER)
        for row in rows:
            w.writerow(row)
    return csv_path


# =============================================================================
# plot_spearman_boxplot
# =============================================================================

def test_plot_spearman_boxplot_outputs(tmp_path):
    """Plot returns PNG + CSV + _meta.json paths; files exist; no .tmp orphans."""
    from nucleicbert.coevolution import plot_spearman_boxplot
    _write_summary_csv_fixture(
        tmp_path,
        [("RF00001", 0.40, 0.30, 500.0),
         ("RF00005", 0.50, 0.35, 256.0),
         ("RF00028", 0.55, 0.40, 1000.0)],
    )
    paths = plot_spearman_boxplot(tmp_path)
    agg = tmp_path / "_aggregate"
    expected_png = agg / "spearman_boxplot.png"
    expected_csv = agg / "spearman_boxplot.csv"
    expected_meta = agg / "spearman_boxplot_meta.json"
    assert expected_png in paths
    assert expected_csv in paths
    assert expected_meta in paths
    assert expected_png.is_file()
    assert expected_csv.is_file()
    assert expected_meta.is_file()
    # No .tmp.* orphans from atomic-write path.
    assert list(agg.glob("*.tmp.*")) == []


def test_plot_spearman_boxplot_companion_csv_has_both_metrics(tmp_path):
    """Figure renders spearman_r only, but companion CSV carries BOTH metrics."""
    from nucleicbert.coevolution import plot_spearman_boxplot
    _write_summary_csv_fixture(
        tmp_path,
        [("RF00001", 0.40, 0.30, 500.0),
         ("RF00005", 0.50, 0.35, 256.0),
         ("RF00028", 0.55, 0.40, 1000.0)],
    )
    plot_spearman_boxplot(tmp_path)
    csv_path = tmp_path / "_aggregate" / "spearman_boxplot.csv"
    first_line = csv_path.read_bytes().split(b"\n", 1)[0]
    assert first_line == b"family,method,baseline,metric,mean,std", (
        f"schema mismatch: got {first_line!r}"
    )
    # Companion CSV has rows with metric='topk_overlap' too.
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        metrics_seen = {row["metric"] for row in reader}
    assert "spearman_r" in metrics_seen
    assert "topk_overlap" in metrics_seen, (
        "companion CSV must carry topk_overlap even though figure is spearman_r only"
    )


def test_plot_spearman_boxplot_deterministic(tmp_path):
    """Re-running plot on the same summary.csv produces byte-identical PNG."""
    from nucleicbert.coevolution import plot_spearman_boxplot
    _write_summary_csv_fixture(
        tmp_path,
        [("RF00001", 0.40, 0.30, 500.0),
         ("RF00005", 0.50, 0.35, 256.0),
         ("RF00028", 0.55, 0.40, 1000.0)],
    )
    plot_spearman_boxplot(tmp_path)
    png_path = tmp_path / "_aggregate" / "spearman_boxplot.png"
    png_bytes_1 = png_path.read_bytes()
    plot_spearman_boxplot(tmp_path)
    png_bytes_2 = png_path.read_bytes()
    assert png_bytes_1 == png_bytes_2, "PNG bytes must be identical across runs"


def test_plot_spearman_boxplot_single_family_annotation(tmp_path):
    """1-family tier still renders; _meta.json reports n_families_rendered=1."""
    from nucleicbert.coevolution import plot_spearman_boxplot
    _write_summary_csv_fixture(tmp_path, [("RF00005", 0.50, 0.35, 256.0)])
    plot_spearman_boxplot(tmp_path)
    meta_path = tmp_path / "_aggregate" / "spearman_boxplot_meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta.get("n_families_rendered") == 1, (
        f"1-family tier must report n_families_rendered=1, got {meta!r}"
    )


# =============================================================================
# plot_precision_heatmap
# =============================================================================

def test_plot_precision_heatmap_outputs(tmp_path):
    """plot_precision_heatmap writes PNG + CSV + _meta.json triple."""
    from nucleicbert.coevolution import plot_precision_heatmap
    # Seed summary.csv so family axis can be constructed.
    _write_summary_csv_fixture(
        tmp_path,
        [("RF00001", 0.40, 0.30, 500.0),
         ("RF00005", 0.50, 0.35, 256.0),
         ("RF00028", 0.55, 0.40, 1000.0)],
    )
    rows = []
    for family in ("RF00001", "RF00005", "RF00028"):
        for method in _METHODS:
            rows.append((family, method, 0.42, 70, 5))
    _write_precision_csv_fixture(tmp_path, rows)
    plot_precision_heatmap(tmp_path)
    agg = tmp_path / "_aggregate"
    assert (agg / "precision_heatmap.png").is_file()
    assert (agg / "precision_heatmap.csv").is_file()
    assert (agg / "precision_heatmap_meta.json").is_file()


def test_plot_precision_heatmap_nan_cells_for_missing_families(tmp_path):
    """Family axis includes all summary.csv families; missing cells are n/a."""
    from nucleicbert.coevolution import plot_precision_heatmap
    # Two families in summary.csv; only one has precision rows.
    _write_summary_csv_fixture(
        tmp_path,
        [("RF00001", 0.40, 0.30, 500.0),
         ("RF00002", 0.50, 0.35, 256.0)],
    )
    rows = [(f"RF00001", method, 0.42, 70, 5) for method in _METHODS]
    _write_precision_csv_fixture(tmp_path, rows)
    plot_precision_heatmap(tmp_path)
    meta = json.loads(
        (tmp_path / "_aggregate" / "precision_heatmap_meta.json").read_text()
    )
    assert meta.get("n_families_rendered") == 2, (
        f"family axis includes all summary.csv families, got {meta!r}"
    )
    # Companion CSV contains the missing cell with 'n/a' or empty value.
    csv_path = tmp_path / "_aggregate" / "precision_heatmap.csv"
    content = csv_path.read_text()
    # Either 'n/a' substring present OR an empty-value cell for RF00002 appears.
    assert "RF00002" in content, "missing-data family row must still appear in companion CSV"
    has_na_marker = ("n/a" in content) or (",," in content)
    assert has_na_marker, (
        f"missing cell must serialize as 'n/a' or empty value, content snippet={content[:300]!r}"
    )


def test_plot_precision_heatmap_short_circuit_all_missing(tmp_path, capsys):
    """Zero-row precision.csv → no PNG emitted, stderr log explains skip."""
    from nucleicbert.coevolution import plot_precision_heatmap
    _write_summary_csv_fixture(tmp_path, [("RF00001", 0.40, 0.30, 500.0)])
    # Header-only precision.csv (zero data rows).
    _write_precision_csv_fixture(tmp_path, [])
    paths = plot_precision_heatmap(tmp_path)
    png_path = tmp_path / "_aggregate" / "precision_heatmap.png"
    # Returned list must NOT contain the PNG path (or PNG must not exist).
    assert png_path not in paths or not png_path.exists(), (
        "zero-row precision.csv must short-circuit PNG emission"
    )
    assert not png_path.exists(), (
        f"PNG must not exist when all families lack precision_at_k, found {png_path}"
    )
    captured = capsys.readouterr()
    assert (
        "No families have precision_at_k; skipping precision_heatmap"
        in captured.err
    ), (
        f"stderr must log short-circuit reason, got stderr={captured.err!r}"
    )


def test_plot_precision_heatmap_deterministic(tmp_path):
    """precision_heatmap PNG bytes identical across re-runs."""
    from nucleicbert.coevolution import plot_precision_heatmap
    _write_summary_csv_fixture(
        tmp_path,
        [("RF00001", 0.40, 0.30, 500.0),
         ("RF00005", 0.50, 0.35, 256.0),
         ("RF00028", 0.55, 0.40, 1000.0)],
    )
    rows = []
    for family in ("RF00001", "RF00005", "RF00028"):
        for method in _METHODS:
            rows.append((family, method, 0.42, 70, 5))
    _write_precision_csv_fixture(tmp_path, rows)
    plot_precision_heatmap(tmp_path)
    png_path = tmp_path / "_aggregate" / "precision_heatmap.png"
    png_bytes_1 = png_path.read_bytes()
    plot_precision_heatmap(tmp_path)
    png_bytes_2 = png_path.read_bytes()
    assert png_bytes_1 == png_bytes_2, "precision_heatmap PNG bytes must match"


# =============================================================================
# plot_meff_scatter
# =============================================================================

def test_plot_meff_scatter_outputs(tmp_path):
    """meff_scatter emits PNG + CSV + _meta.json; companion CSV schema locked."""
    from nucleicbert.coevolution import plot_meff_scatter
    _write_summary_csv_fixture(tmp_path, [("RF00005", 0.50, 0.35, 256.0)])
    plot_meff_scatter(tmp_path)
    agg = tmp_path / "_aggregate"
    assert (agg / "meff_scatter.png").is_file()
    assert (agg / "meff_scatter.csv").is_file()
    assert (agg / "meff_scatter_meta.json").is_file()
    csv_path = agg / "meff_scatter.csv"
    first_line = csv_path.read_bytes().split(b"\n", 1)[0]
    assert first_line == (
        b"family,method,baseline,m_eff,spearman_r_mean,spearman_r_std,n_sequences"
    ), f"schema mismatch: got {first_line!r}"


def test_plot_meff_scatter_regression_drawn_when_nge3(tmp_path):
    """With n_families>=3, regression applied; meta carries slope/R² per method."""
    from nucleicbert.coevolution import plot_meff_scatter
    _write_summary_csv_fixture(
        tmp_path,
        [("RF00001", 0.30, 0.25, 100.0),
         ("RF00005", 0.45, 0.32, 1000.0),
         ("RF00028", 0.60, 0.40, 10000.0)],
    )
    plot_meff_scatter(tmp_path)
    meta = json.loads(
        (tmp_path / "_aggregate" / "meff_scatter_meta.json").read_text()
    )
    assert meta.get("regression_applied") is True, (
        f"n_families>=3 must trigger regression, got meta={meta!r}"
    )
    # Per-method entries must expose slope + R².
    methods_in_meta = meta.get("regression_per_method") or meta.get("per_method") or {}
    assert methods_in_meta, f"meta must list per-method regression results, got meta={meta!r}"
    # At least one method should carry numeric slope + r_squared / R2 / r2 key.
    any_method_ok = False
    for method_name, entry in methods_in_meta.items():
        if not isinstance(entry, dict):
            continue
        has_slope = "slope" in entry
        has_r2 = any(k in entry for k in ("r_squared", "R2", "r2"))
        if has_slope and has_r2:
            any_method_ok = True
            break
    assert any_method_ok, (
        f"at least one method must list slope + r_squared, got {methods_in_meta!r}"
    )


def test_plot_meff_scatter_regression_suppressed_when_nlt3(tmp_path):
    """With only 2 families, regression line is suppressed; meta.regression_applied=False."""
    from nucleicbert.coevolution import plot_meff_scatter
    _write_summary_csv_fixture(
        tmp_path,
        [("RF00001", 0.30, 0.25, 100.0),
         ("RF00005", 0.45, 0.32, 1000.0)],
    )
    plot_meff_scatter(tmp_path)
    meta = json.loads(
        (tmp_path / "_aggregate" / "meff_scatter_meta.json").read_text()
    )
    assert meta.get("regression_applied") is False, (
        f"n<3 must suppress regression, got meta={meta!r}"
    )


def test_plot_meff_scatter_log10_x_transform(tmp_path):
    """X-axis is log10(M_eff); meta.axes.xlabel contains 'log10'."""
    from nucleicbert.coevolution import plot_meff_scatter
    _write_summary_csv_fixture(
        tmp_path,
        [("RF00001", 0.30, 0.25, 100.0),
         ("RF00005", 0.45, 0.32, 1000.0),
         ("RF00028", 0.60, 0.40, 10000.0)],
    )
    plot_meff_scatter(tmp_path)
    meta = json.loads(
        (tmp_path / "_aggregate" / "meff_scatter_meta.json").read_text()
    )
    xlabel = meta.get("axes", {}).get("xlabel", "")
    assert "log10" in xlabel, (
        f"xlabel must indicate log10 transform, got meta.axes.xlabel={xlabel!r}"
    )


def test_plot_meff_scatter_deterministic(tmp_path):
    """meff_scatter PNG bytes identical across re-runs."""
    from nucleicbert.coevolution import plot_meff_scatter
    _write_summary_csv_fixture(
        tmp_path,
        [("RF00001", 0.30, 0.25, 100.0),
         ("RF00005", 0.45, 0.32, 1000.0),
         ("RF00028", 0.60, 0.40, 10000.0)],
    )
    plot_meff_scatter(tmp_path)
    png_path = tmp_path / "_aggregate" / "meff_scatter.png"
    png_bytes_1 = png_path.read_bytes()
    plot_meff_scatter(tmp_path)
    png_bytes_2 = png_path.read_bytes()
    assert png_bytes_1 == png_bytes_2, "meff_scatter PNG bytes must match"


# =============================================================================
# Lazy-symbol wiring + matplotlib/torch isolation
# =============================================================================

def test_lazy_symbols_register_plot_functions():
    """3 plot symbols are registered in _LAZY_SYMBOLS."""
    import nucleicbert.coevolution as nc
    lazy = getattr(nc, "_LAZY_SYMBOLS", None)
    assert isinstance(lazy, dict), (
        "nucleicbert.coevolution._LAZY_SYMBOLS must be a dict"
    )
    for symbol in ("plot_spearman_boxplot", "plot_precision_heatmap", "plot_meff_scatter"):
        assert symbol in lazy, (
            f"{symbol!r} must be registered in _LAZY_SYMBOLS"
        )
        entry = lazy[symbol]
        assert entry == ("nucleicbert.coevolution.aggregate_plots", symbol), (
            f"_LAZY_SYMBOLS[{symbol!r}] must point to aggregate_plots module, "
            f"got {entry!r}"
        )


def test_coevolution_import_stays_matplotlib_free():
    """Plain import of nucleicbert.coevolution must not pull matplotlib."""
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; import nucleicbert.coevolution; "
         "assert 'matplotlib' not in sys.modules, "
         "'matplotlib leaked on import nucleicbert.coevolution'"],
        capture_output=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr.decode()


def test_ols_fit_zero_variance():
    """_ols_fit returns NaN R² when y-variance is zero.

    Defensive isolation test — guards the zero-variance NaN-R² branch that
    integration tests (non-degenerate fixtures) cannot exercise.
    """
    import numpy as np
    from nucleicbert.coevolution.aggregate_plots import _ols_fit
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([0.5, 0.5, 0.5])
    result = _ols_fit(x, y)
    # Expect slope, intercept, R² tuple; R² index 2 must be NaN.
    assert np.isnan(result[2]), (
        f"zero-variance y must give NaN R², got result={result!r}"
    )


def test_aggregate_plots_module_is_torch_free():
    """aggregate_plots.py must stay torch-free at import-time."""
    code = (
        "import sys\n"
        "from nucleicbert.coevolution import aggregate_plots  # noqa: F401\n"
        "assert 'torch' not in sys.modules, "
        "  f'aggregate_plots pulled torch: "
        "{[m for m in sys.modules if \"torch\" in m]}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, timeout=20,
    )
    assert result.returncode == 0, (
        f"aggregate_plots is not torch-free.\nstderr={result.stderr.decode()}"
    )
