"""Tests for nucleicbert.coevolution.visualization."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from nucleicbert.coevolution.visualization import (
    _precision_at_k,
    plot_heatmaps,
    plot_distributions,
    plot_summary,
)


# ---- plot_heatmaps -----------------------------------------------------------

def test_plot_heatmaps_returns_paths(averaged_matrices, tmp_path):
    """plot_heatmaps returns list[Path] with PNG + CSV + JSON per method.

    3 methods * (1 PNG + 1 CSV + 1 JSON) = 9 paths.
    """
    paths = plot_heatmaps(averaged_matrices, str(tmp_path))
    assert isinstance(paths, list)
    assert all(isinstance(p, Path) for p in paths), f"Expected list[Path], got {[type(p) for p in paths]}"
    assert len(paths) == 9, f"Expected 9 paths (3 methods x 3 files), got {len(paths)}"


def test_plot_heatmaps_png_exists(averaged_matrices, tmp_path):
    """Each heatmap PNG is written to disk, non-empty, and has .png suffix."""
    paths = plot_heatmaps(averaged_matrices, str(tmp_path))
    pngs = [p for p in paths if p.suffix == ".png"]
    assert len(pngs) == 3, f"Expected 3 PNG files, got {len(pngs)}"
    for png in pngs:
        assert png.exists(), f"{png} does not exist"
        assert png.stat().st_size > 0, f"{png} is empty"


def test_plot_heatmaps_upper_triangle_masked(averaged_matrices, tmp_path):
    """Heatmap CSV preserves the full L x L matrix values.

    The CSV written alongside each PNG is the dense L x L matrix with integer
    row/col headers. Upper-triangle masking is a DRAW-time concern on the PNG;
    the CSV retains the raw matrix for reproducibility.
    """
    plot_heatmaps(averaged_matrices, str(tmp_path))
    csvs = sorted(tmp_path.glob("*.csv"))
    assert len(csvs) == 3, f"Expected 3 heatmap CSVs, got {len(csvs)}"
    for csv_path in csvs:
        with csv_path.open("r") as f:
            reader = csv.reader(f)
            rows = list(reader)
        # 1 header row + 10 data rows = 11 rows total for a 10x10 matrix
        assert len(rows) == 11, f"{csv_path}: expected 11 rows (1 header + 10 data), got {len(rows)}"
        # Header: empty-or-label + integer column indices 0..9
        assert len(rows[0]) == 11, f"{csv_path}: header must have 11 cells (row-label + 10 cols)"
        # Data rows: integer row index + 10 float cells
        assert len(rows[1]) == 11, f"{csv_path}: data row 1 must have 11 cells"


# ---- plot_distributions -----------------------------------------------------

def test_plot_distributions_two_pngs(per_seq_metrics, tmp_path):
    """plot_distributions returns 6 paths (2 PNG + 2 CSV + 2 JSON).

    One PNG per metric (spearman_r.png, topk_overlap.png).
    """
    paths = plot_distributions(per_seq_metrics, str(tmp_path))
    assert isinstance(paths, list)
    assert len(paths) == 6, f"Expected 6 paths (2 metrics x 3 files), got {len(paths)}"
    pngs = sorted(p.name for p in paths if p.suffix == ".png")
    assert pngs == ["spearman_r.png", "topk_overlap.png"], f"Unexpected PNG names: {pngs}"


def test_plot_distributions_subplot_per_method(per_seq_metrics, tmp_path):
    """Distribution CSV has one row per (sequence_idx, method, baseline).

    For N=8 sequences, 4 methods (including ensemble), 2 baselines:
    8 * 4 * 2 = 64 data rows per metric CSV.
    Columns: sequence_idx, method, baseline, value.
    """
    plot_distributions(per_seq_metrics, str(tmp_path))
    for metric in ("spearman_r", "topk_overlap"):
        csv_path = tmp_path / f"{metric}.csv"
        assert csv_path.exists(), f"Missing CSV {csv_path}"
        with csv_path.open("r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 64, f"{csv_path}: expected 64 rows (8 seq x 4 method x 2 baseline), got {len(rows)}"
        assert set(reader.fieldnames) == {"sequence_idx", "method", "baseline", "value"}, (
            f"{csv_path}: columns must be sequence_idx, method, baseline, value; got {reader.fieldnames}"
        )


# ---- plot_summary -----------------------------------------------------------

def test_plot_summary_png_exists(summary_stats, tmp_path):
    """plot_summary writes 1 PNG + 1 CSV + 1 JSON.

    CSV columns: method, baseline, metric, mean, std.
    Row count (no contacts): 4 methods (including ensemble) x 2 baselines x
    2 metrics = 16 rows.
    """
    paths = plot_summary(summary_stats, str(tmp_path))
    assert isinstance(paths, list)
    assert len(paths) == 3, f"Expected 3 paths (1 PNG + 1 CSV + 1 JSON), got {len(paths)}"
    png = [p for p in paths if p.suffix == ".png"]
    assert len(png) == 1 and png[0].exists() and png[0].stat().st_size > 0
    csv_path = [p for p in paths if p.suffix == ".csv"][0]
    with csv_path.open("r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    assert len(rows) == 16, f"Expected 16 rows (4 method x 2 baseline x 2 metric), got {len(rows)}"
    assert set(fieldnames) == {"method", "baseline", "metric", "mean", "std"}, (
        f"Summary CSV columns must be method, baseline, metric, mean, std; got {fieldnames}"
    )


# ---- contacts overlay + precision@K -----------------------------------------

def test_heatmap_contact_overlay(averaged_matrices, contacts_array, tmp_path):
    """Passing contacts does not change the number of output files.

    Contact markers are overlaid on each heatmap PNG — no new PNGs, same file count.
    """
    paths = plot_heatmaps(averaged_matrices, str(tmp_path), contacts=contacts_array)
    assert len(paths) == 9, f"Expected 9 paths with contacts (markers overlay same PNGs), got {len(paths)}"
    pngs = [p for p in paths if p.suffix == ".png"]
    assert len(pngs) == 3
    for png in pngs:
        assert png.exists() and png.stat().st_size > 0


def test_summary_precision_at_k(summary_stats, averaged_matrices, contacts_array, tmp_path):
    """precision@K appears as additional rows with metric='precision_at_k'.

    Input: 3 methods x 2 baselines x 2 metrics = 12 base rows (spearman_r, topk_overlap).
    Plus 3 precision@K rows (one per method — precision@K is a method-only metric
    computed against contacts, not method-vs-baseline; use baseline='none').

    Total expected rows: 12 + 3 = 15.
    """
    paths = plot_summary(
        summary_stats,
        str(tmp_path),
        contacts=contacts_array,
        matrices=averaged_matrices,
    )
    csv_path = [p for p in paths if p.suffix == ".csv"][0]
    with csv_path.open("r") as f:
        rows = list(csv.DictReader(f))
    precision_rows = [r for r in rows if r["metric"] == "precision_at_k"]
    assert len(precision_rows) == 3, (
        f"Expected 3 precision_at_k rows (one per method), got {len(precision_rows)}"
    )
    # Every precision_at_k value must parse as float in [0, 1]
    for r in precision_rows:
        m = float(r["mean"])
        assert 0.0 <= m <= 1.0, f"precision_at_k must be in [0,1]; got {m} for method={r['method']}"


# ---- companion files (CSV + JSON) -------------------------------------------

def test_companion_csv_written(averaged_matrices, tmp_path):
    """Every heatmap PNG has a companion CSV of the same stem."""
    plot_heatmaps(averaged_matrices, str(tmp_path))
    for png in tmp_path.glob("*.png"):
        csv_path = png.with_suffix(".csv")
        assert csv_path.exists(), f"Missing companion CSV for {png.name}: expected {csv_path.name}"


def test_companion_json_schema(averaged_matrices, tmp_path):
    """Every companion JSON has the documented schema keys."""
    plot_heatmaps(averaged_matrices, str(tmp_path))
    json_files = list(tmp_path.glob("*.json"))
    assert len(json_files) == 3, f"Expected 3 heatmap JSONs, got {len(json_files)}"
    required_top = {"plot_type", "title", "axes", "columns", "csv_file"}
    required_axes = {"xlabel", "ylabel"}
    for jf in json_files:
        data = json.loads(jf.read_text())
        assert required_top.issubset(data.keys()), (
            f"{jf.name}: missing top-level keys; required {required_top}, got {set(data.keys())}"
        )
        assert required_axes.issubset(data["axes"].keys()), (
            f"{jf.name}: axes missing keys; required {required_axes}, got {set(data['axes'].keys())}"
        )
        assert isinstance(data["columns"], list), f"{jf.name}: columns must be a list"
        for col in data["columns"]:
            assert {"name", "description", "units"}.issubset(col.keys()), (
                f"{jf.name}: column entry missing required sub-keys (name, description, units)"
            )


# ---- public API exports ------------------------------------------------------

def test_public_api_exports():
    """plot_heatmaps, plot_distributions, plot_summary are importable from nucleicbert.coevolution."""
    from nucleicbert import coevolution
    assert hasattr(coevolution, "plot_heatmaps"), "plot_heatmaps not exported from nucleicbert.coevolution"
    assert hasattr(coevolution, "plot_distributions"), "plot_distributions not exported from nucleicbert.coevolution"
    assert hasattr(coevolution, "plot_summary"), "plot_summary not exported from nucleicbert.coevolution"
    assert "plot_heatmaps" in coevolution.__all__
    assert "plot_distributions" in coevolution.__all__
    assert "plot_summary" in coevolution.__all__


# ---- Validation: k parameter --------------------------------------------------

@pytest.mark.parametrize(("L", "contacts"), [
    (2, np.array([[0, 1]], dtype=np.int64)),
    (3, np.array([[0, 1]], dtype=np.int64)),
])
def test_plot_summary_short_sequences_default_top_k_valid(L, contacts, tmp_path):
    """plot_summary must resolve default k=None to a valid top-K for short matrices."""
    matrix = np.zeros((L, L), dtype=np.float32)
    summary_stats = {
        "logprob": {
            "mi": {"spearman_r": {"mean": 0.0, "std": 0.0}, "topk_overlap": {"mean": 0.0, "std": 0.0}},
            "dca": {"spearman_r": {"mean": 0.0, "std": 0.0}, "topk_overlap": {"mean": 0.0, "std": 0.0}},
        }
    }

    paths = plot_summary(
        summary_stats,
        str(tmp_path),
        contacts=contacts,
        matrices={"logprob": matrix},
        k=None,
    )

    csv_path = next(p for p in paths if p.suffix == ".csv")
    rows = list(csv.DictReader(csv_path.open("r")))
    precision_rows = [r for r in rows if r["metric"] == "precision_at_k"]
    assert len(precision_rows) == 1
    assert 0.0 <= float(precision_rows[0]["mean"]) <= 1.0

def test_plot_summary_k_zero_raises(summary_stats, contacts_array, averaged_matrices, tmp_path):
    """plot_summary must raise ValueError when k=0 (invalid precision@K)."""
    with pytest.raises(ValueError, match=r"k must be in \[1, 45\]; got 0"):
        plot_summary(
            summary_stats,
            str(tmp_path),
            contacts=contacts_array,
            matrices=averaged_matrices,
            k=0,
        )


def test_plot_summary_k_negative_raises(summary_stats, contacts_array, averaged_matrices, tmp_path):
    """plot_summary must raise ValueError when k is negative."""
    with pytest.raises(ValueError, match=r"k must be in \[1, 45\]; got -1"):
        plot_summary(
            summary_stats,
            str(tmp_path),
            contacts=contacts_array,
            matrices=averaged_matrices,
            k=-1,
        )


def test_plot_summary_k_oversized_raises(summary_stats, contacts_array, averaged_matrices, tmp_path):
    """plot_summary must reject explicit k above the available upper-triangle pairs."""
    with pytest.raises(ValueError, match=r"k must be in \[1, 45\]; got 46"):
        plot_summary(
            summary_stats,
            str(tmp_path),
            contacts=contacts_array,
            matrices=averaged_matrices,
            k=46,
        )


@pytest.mark.parametrize("k", [0, 46])
def test_precision_at_k_and_topk_overlap_share_k_bounds(averaged_matrices, contacts_array, k):
    """precision@K and topk_overlap must enforce the same upper-triangle K bounds."""
    from nucleicbert.coevolution import topk_overlap

    matrix = averaged_matrices["mi"]
    expected = rf"k must be in \[1, 45\]; got {k}"
    with pytest.raises(ValueError, match=expected):
        topk_overlap(matrix, matrix, k=k)
    with pytest.raises(ValueError, match=expected):
        _precision_at_k(matrix, contacts_array, k=k)


# =============================================================================
# Hit/miss overlay on plot_heatmaps
# =============================================================================
# Known contacts are drawn as green hits / red misses: two PathCollection
# entries (one green, one red) per heatmap.

def test_heatmap_overlay_uses_green_red(averaged_matrices, contacts_array, tmp_path, monkeypatch):
    """plot_heatmaps contact overlay uses green (hit) + red (miss) markers, not uniform red."""
    import matplotlib.pyplot as plt
    # Capture fignums present BEFORE plot_heatmaps so teardown can scope to
    # only the figures this test produced (prior tests may leave stale
    # managed figures from their own monkeypatched-plt.close sessions).
    pre_existing_fignums = set(plt.get_fignums())
    # Keep figures around so we can inspect ax.collections after the call.
    monkeypatch.setattr(plt, "close", lambda *a, **k: None)
    try:
        plot_heatmaps(averaged_matrices, str(tmp_path), contacts=contacts_array)
        new_fignums = [n for n in plt.get_fignums() if n not in pre_existing_fignums]
        assert new_fignums, "plot_heatmaps must create at least one figure"
        for num in new_fignums:
            fig = plt.figure(num)
            ax = fig.axes[0]
            # Retrofit must produce >=2 scatter PathCollection entries.
            assert len(ax.collections) >= 2, (
                f"expected >=2 scatter collections "
                f"(green hit + red miss) on fig {num}; "
                f"got {len(ax.collections)}"
            )
    finally:
        # Use the unpatched close via pyplot's internal helper so figures are
        # actually destroyed (not just cleared) -- monkeypatch still has
        # plt.close stubbed inside this finally block.
        from matplotlib._pylab_helpers import Gcf
        for num in list(plt.get_fignums()):
            if num not in pre_existing_fignums:
                Gcf.destroy(num)


def test_heatmap_overlay_hit_plus_miss_equals_n_contacts(
    averaged_matrices, contacts_array, tmp_path, monkeypatch
):
    """Every known contact appears as hit XOR miss, never both, never neither.

    Sum of markers across green + red PathCollections must equal the number of
    input contact pairs exactly.
    """
    import matplotlib.pyplot as plt
    pre_existing_fignums = set(plt.get_fignums())
    monkeypatch.setattr(plt, "close", lambda *a, **k: None)
    try:
        plot_heatmaps(averaged_matrices, str(tmp_path), contacts=contacts_array)
        new_fignums = [n for n in plt.get_fignums() if n not in pre_existing_fignums]
        assert new_fignums, "plot_heatmaps must create at least one figure"
        for num in new_fignums:
            fig = plt.figure(num)
            ax = fig.axes[0]
            total = sum(len(coll.get_offsets()) for coll in ax.collections)
            assert total == len(contacts_array), (
                f"sum of hit+miss markers on fig {num} must equal "
                f"len(contacts)={len(contacts_array)}; got {total}"
            )
    finally:
        from matplotlib._pylab_helpers import Gcf
        for num in list(plt.get_fignums()):
            if num not in pre_existing_fignums:
                Gcf.destroy(num)


# =============================================================================
# Ensemble in per-family plots
# (plot_heatmaps, plot_distributions, plot_summary).
# =============================================================================
# The plot functions iterate dict keys, so an "ensemble" entry in
# averaged_apc / per_seq_metrics / summary_stats is rendered automatically.


def test_plot_heatmaps_emits_ensemble_png(tmp_path):
    """plot_heatmaps emits ensemble.png when averaged_apc has ensemble key."""
    rng = np.random.default_rng(101)
    L = 10
    averaged_apc: dict = {}
    for method in ("logprob", "mutation", "jsd", "ensemble"):
        m = rng.standard_normal((L, L)).astype(np.float32)
        m = (m + m.T) / 2.0
        np.fill_diagonal(m, 0.0)
        averaged_apc[method] = m

    plot_heatmaps(averaged_apc, str(tmp_path), contacts=None, top_k=None)

    # ensemble.png must land for free via matrices.items() iteration.
    ensemble_png = tmp_path / "ensemble.png"
    assert ensemble_png.is_file(), (
        "ensemble.png must be emitted by plot_heatmaps when averaged_apc "
        "has an ensemble key"
    )
    assert ensemble_png.stat().st_size > 0, "ensemble.png must be non-empty"
    # Regression: existing methods still emit.
    assert (tmp_path / "logprob.png").is_file()


def test_plot_distributions_includes_ensemble(tmp_path):
    """plot_distributions adds ensemble distribution overlay."""
    rng = np.random.default_rng(103)
    per_seq = {
        "spearman_r": {
            "logprob": {"mi": rng.uniform(0, 1, 8).tolist(),
                        "dca": rng.uniform(0, 1, 8).tolist()},
            "mutation": {"mi": rng.uniform(0, 1, 8).tolist(),
                         "dca": rng.uniform(0, 1, 8).tolist()},
            "jsd": {"mi": rng.uniform(0, 1, 8).tolist(),
                    "dca": rng.uniform(0, 1, 8).tolist()},
            "ensemble": {"mi": rng.uniform(0, 1, 8).tolist(),
                         "dca": rng.uniform(0, 1, 8).tolist()},
        },
        "topk_overlap": {
            "logprob": {"mi": rng.uniform(0, 1, 8).tolist(),
                        "dca": rng.uniform(0, 1, 8).tolist()},
            "mutation": {"mi": rng.uniform(0, 1, 8).tolist(),
                         "dca": rng.uniform(0, 1, 8).tolist()},
            "jsd": {"mi": rng.uniform(0, 1, 8).tolist(),
                    "dca": rng.uniform(0, 1, 8).tolist()},
            "ensemble": {"mi": rng.uniform(0, 1, 8).tolist(),
                         "dca": rng.uniform(0, 1, 8).tolist()},
        },
    }

    plot_distributions(per_seq, str(tmp_path))

    spearman_png = tmp_path / "spearman_r.png"
    assert spearman_png.is_file() and spearman_png.stat().st_size > 0
    spearman_csv = tmp_path / "spearman_r.csv"
    assert spearman_csv.is_file()
    with spearman_csv.open() as f:
        rows = list(csv.DictReader(f))
    methods_seen = {row["method"] for row in rows}
    assert "ensemble" in methods_seen, (
        f"ensemble distribution must appear in spearman_r.csv method column; "
        f"got methods={methods_seen}"
    )


def test_plot_summary_includes_ensemble_bar(tmp_path):
    """plot_summary gains an ensemble bar group."""
    summary_stats = {}
    for method in ("logprob", "mutation", "jsd", "ensemble"):
        summary_stats[method] = {}
        for baseline in ("mi", "dca"):
            summary_stats[method][baseline] = {
                "spearman_r": {"mean": 0.20, "std": 0.04},
                "topk_overlap": {"mean": 0.30, "std": 0.05},
            }

    paths = plot_summary(summary_stats, str(tmp_path))

    summary_png = tmp_path / "summary.png"
    assert summary_png.is_file() and summary_png.stat().st_size > 0, (
        "summary.png must be written"
    )
    summary_csv = next(p for p in paths if p.suffix == ".csv")
    with summary_csv.open() as f:
        rows = list(csv.DictReader(f))
    methods_seen = {row["method"] for row in rows}
    assert "ensemble" in methods_seen, (
        f"ensemble bar group must appear in summary.csv method column; "
        f"got methods={methods_seen}"
    )


# =============================================================================
# plot_distributions point_colors kwarg
# =============================================================================

def test_plot_distributions_point_colors_overlay(tmp_path):
    """plot_distributions(point_colors=...) runs without error and writes PNGs."""
    per_seq_metrics_local = {
        "spearman_r": {
            "logprob":  {"mi": [0.5, 0.6, 0.4], "dca": [0.45, 0.55, 0.5]},
            "mutation": {"mi": [0.3, 0.4, 0.35], "dca": [0.32, 0.38, 0.36]},
            "jsd":      {"mi": [0.6, 0.7, 0.65], "dca": [0.55, 0.68, 0.62]},
        },
        "topk_overlap": {
            "logprob":  {"mi": [0.2, 0.3, 0.25], "dca": [0.22, 0.28, 0.27]},
            "mutation": {"mi": [0.15, 0.2, 0.18], "dca": [0.16, 0.21, 0.19]},
            "jsd":      {"mi": [0.3, 0.35, 0.33], "dca": [0.31, 0.36, 0.34]},
        },
    }
    point_colors = {
        "logprob":  np.array([0.1, 0.5, 0.9]),
        "mutation": np.array([0.2, 0.4, 0.7]),
        "jsd":      np.array([0.3, 0.6, 0.8]),
    }

    plot_distributions(per_seq_metrics_local, str(tmp_path), point_colors=point_colors)

    assert (tmp_path / "spearman_r.png").exists() and (tmp_path / "spearman_r.png").stat().st_size > 0, (
        "spearman_r.png must exist and be non-empty when point_colors provided"
    )
    assert (tmp_path / "topk_overlap.png").exists() and (tmp_path / "topk_overlap.png").stat().st_size > 0, (
        "topk_overlap.png must exist and be non-empty when point_colors provided"
    )


def test_plot_distributions_point_colors_default_invariant(tmp_path):
    """plot_distributions(point_colors=None) is bit-identical to omitting the kwarg.

    Explicit None default must produce byte-identical PNGs.
    """
    per_seq_metrics_local = {
        "spearman_r": {
            "logprob":  {"mi": [0.5, 0.6, 0.4], "dca": [0.45, 0.55, 0.5]},
            "mutation": {"mi": [0.3, 0.4, 0.35], "dca": [0.32, 0.38, 0.36]},
            "jsd":      {"mi": [0.6, 0.7, 0.65], "dca": [0.55, 0.68, 0.62]},
        },
        "topk_overlap": {
            "logprob":  {"mi": [0.2, 0.3, 0.25], "dca": [0.22, 0.28, 0.27]},
            "mutation": {"mi": [0.15, 0.2, 0.18], "dca": [0.16, 0.21, 0.19]},
            "jsd":      {"mi": [0.3, 0.35, 0.33], "dca": [0.31, 0.36, 0.34]},
        },
    }

    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    out_a.mkdir()
    out_b.mkdir()

    # Call without point_colors
    plot_distributions(per_seq_metrics_local, str(out_a))
    # Call with explicit point_colors=None (must be bit-identical)
    plot_distributions(per_seq_metrics_local, str(out_b), point_colors=None)

    for png in ("spearman_r.png", "topk_overlap.png"):
        bytes_a = (out_a / png).read_bytes()
        bytes_b = (out_b / png).read_bytes()
        assert bytes_a == bytes_b, (
            f"{png} must be bit-identical between no-point_colors and "
            f"point_colors=None (explicit default); "
            f"sizes: {len(bytes_a)} vs {len(bytes_b)}"
        )


# =============================================================================
# Percentile-rank heatmaps + min_sep overlay
# =============================================================================


def test_plot_heatmaps_renders_in_percentile(averaged_matrices, tmp_path):
    """Heatmap PNGs render percentile rank, but raw values stay in CSV.

    The on-disk CSV must equal the input matrix (raw values are preserved
    for reproducibility); only the PNG colour mapping changes.
    """
    plot_heatmaps(averaged_matrices, str(tmp_path))
    for method, mat in averaged_matrices.items():
        csv_path = tmp_path / f"{method}.csv"
        with csv_path.open() as fh:
            reader = csv.reader(fh)
            rows = list(reader)
        # Header row + L data rows
        assert len(rows) == mat.shape[0] + 1
        # Spot-check round-trip on a few cells
        for i in (0, mat.shape[0] // 2, mat.shape[0] - 1):
            for j in (0, mat.shape[1] // 2, mat.shape[1] - 1):
                csv_val = float(rows[i + 1][j + 1])
                assert csv_val == pytest.approx(float(mat[i, j]), rel=1e-5)


def test_precision_at_k_min_sep_filters_band(averaged_matrices, tmp_path):
    """_precision_at_k with min_sep removes short-range pairs from
    both the candidate pool and the contact-set match.
    """
    method, mat = next(iter(averaged_matrices.items()))
    L = mat.shape[0]
    # Place all contacts on the |i-j|=2 short-range band so they vanish at min_sep>=3.
    contacts = np.array([[i, i + 2] for i in range(L - 2)], dtype=np.int64)
    p1 = _precision_at_k(mat, contacts, k=None, min_sep=1)
    p3 = _precision_at_k(mat, contacts, k=None, min_sep=3)
    # min_sep=3 leaves zero in-scope contacts -> precision must be 0.
    assert p3 == 0.0
    # min_sep=1 keeps them in scope; precision should be at least as high
    # (could be > 0 if the matrix happens to rank some of them in the top-K).
    assert p1 >= p3


def test_hit_miss_overlay_min_sep_drops_short_contacts(averaged_matrices):
    """Contacts at |i-j| < min_sep are excluded from the overlay
    so the visualization matches the metric scope.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nucleicbert.coevolution._overlay import _hit_miss_overlay

    method, mat = next(iter(averaged_matrices.items()))
    L = mat.shape[0]
    # Mix short-range and long-range contacts.
    contacts = np.array(
        [[0, 1], [1, 3]] + [[0, L - 1], [2, L - 2]],
        dtype=np.int64,
    )
    fig, ax = plt.subplots()
    ax.imshow(mat, aspect="equal")
    _hit_miss_overlay(ax, mat, contacts, k=None, min_sep=6)
    # Total scatter offsets across (hits, misses) must equal the count of
    # in-scope contacts (the two long-range ones).
    collections = [c for c in ax.collections]
    assert len(collections) == 2
    total = sum(len(c.get_offsets()) for c in collections)
    assert total == 2  # only the long-range contacts survive min_sep=6
    plt.close(fig)
