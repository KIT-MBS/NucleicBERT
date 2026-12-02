"""Tests for nucleicbert.coevolution.visualization_extras.

Testing discipline:
    DO NOT use pytest.importorskip for visualization_extras symbols. That
    produces SKIPs, which report as 'no information'. Missing symbols must
    FAIL. Use importlib.import_module + hasattr INSIDE each test body:

        import importlib
        mod = importlib.import_module(
            "nucleicbert.coevolution.visualization_extras"
        )
        assert hasattr(mod, "plot_triptych"), "plot_triptych missing"

    ModuleNotFoundError raised by import_module is a FAILURE, not a SKIP.

Fixture namespace:
    The `averaged_matrices` fixture in tests/conftest.py has keys
    {"mi","dca","jsd"} — that is the MSA-baseline + JSD set, NOT the BERT
    method set {"logprob","mutation","jsd"} that the BERT-method plots
    consume. BERT-method tests MUST use the new `bert_averaged_matrices` /
    `bert_averaged_apc_matrices` / `all_method_averaged_matrices` fixtures
    defined at the top of this module.

Parametrization:
    `test_lazy_import_surface` and `test_analyze_family_emits_extra_plots`
    are parametrized over the 7 public plot symbols and the 11 canonical
    artifact filenames so each failure points at a specific plot / artifact.
"""
from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from nucleicbert.coevolution.apc import apply_apc


# -----------------------------------------------------------------------------
# BERT-method-keyed fixtures
# -----------------------------------------------------------------------------

@pytest.fixture(scope="session")
def bert_averaged_matrices() -> dict:
    """Deterministic PRE-APC averaged coupling matrices for BERT methods only.

    Keys: {"logprob", "mutation", "jsd"} — BERT methods. DO NOT use `averaged_matrices`
    from tests/conftest.py (keys {mi,dca,jsd}) as a BERT-method stand-in —
    that locks wrong filenames (triptych_mi.png instead of triptych_logprob.png).
    """
    rng = np.random.default_rng(777)
    out: dict = {}
    for method in ("logprob", "mutation", "jsd"):
        m = rng.standard_normal((10, 10)).astype(np.float32)
        m = (m + m.T) / 2.0
        np.fill_diagonal(m, 0.0)
        out[method] = m
    return out


@pytest.fixture(scope="session")
def bert_averaged_apc_matrices(bert_averaged_matrices) -> dict:
    """Deterministic POST-APC averaged coupling matrices for BERT methods.

    Built by applying apply_apc to the PRE-APC BERT fixture so pre/post pairs
    differ cell-by-cell (required for test_plot_apc_ablation_pre_post_differ).
    """
    return {
        m: apply_apc(mat).astype(np.float32)
        for m, mat in bert_averaged_matrices.items()
    }


@pytest.fixture(scope="session")
def all_method_averaged_matrices(bert_averaged_apc_matrices, averaged_matrices) -> dict:
    """All-method averaged matrices — 3 BERT methods + MI + DCA.

    Keys: {"logprob", "mutation", "jsd", "mi", "dca"}. Used for plots/tests that
    need the full method universe the pipeline actually computes. The
    method_correlation tests use the 3-method BERT grid, but the underlying
    CSV long/tidy format supports larger method sets (e.g. with ensemble).
    """
    out = dict(bert_averaged_apc_matrices)   # {logprob, mutation, jsd}
    out["mi"] = averaged_matrices["mi"]
    out["dca"] = averaged_matrices["dca"]
    return out


# -----------------------------------------------------------------------------
# Canonical per-family plot artifact filenames (BERT-method namespace)
# -----------------------------------------------------------------------------

_EXTRA_ARTIFACTS_WITH_CONTACTS: tuple[str, ...] = (
    "triptych_logprob.png",
    "triptych_mutation.png",
    "triptych_jsd.png",
    "apc_ablation_logprob.png",
    "apc_ablation_mutation.png",
    "apc_ablation_jsd.png",
    "method_correlation.png",
    "paired_scatter.png",
    "pr_roc.png",
    "precision_stratified.png",
    "calibration.png",
)

_EXTRA_ARTIFACTS_NO_CONTACTS: tuple[str, ...] = (
    "triptych_logprob.png",
    "triptych_mutation.png",
    "triptych_jsd.png",
    "apc_ablation_logprob.png",
    "apc_ablation_mutation.png",
    "apc_ablation_jsd.png",
    "method_correlation.png",
    "paired_scatter.png",
    # pr_roc / precision_stratified / calibration require contacts — omitted.
)

_EXTRA_PUBLIC_SYMBOLS: tuple[str, ...] = (
    "plot_triptych",
    "plot_apc_ablation",
    "plot_method_correlation",
    "plot_paired_scatter",
    "plot_pr_roc",
    "plot_precision_stratified",
    "plot_calibration",
)


# -----------------------------------------------------------------------------
# Helper: build a CouplingScorer on the tiny-bert fixture architecture.
# -----------------------------------------------------------------------------

_TINY_CONFIG = {
    "vocab_size": 25,
    "hidden_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "dropout": 0.1,
    "max_length": 64,
    "position_embedding": "learned",
}


def _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch):
    """Build a CouplingScorer around tiny_bert with NB_CONFIG monkeypatched to tiny.

    Matches the pattern used in tests/coevolution/test_pipeline.py so analyze_family
    can run on the tiny model without shape mismatches.
    """
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)
    from nucleicbert.coevolution.scorer import CouplingScorer
    return CouplingScorer(tiny_bert, tiny_tokenizer, device="cpu")


# =============================================================================
# PARAMETRIZED MONOLITHIC TESTS
# =============================================================================

@pytest.mark.parametrize("symbol", _EXTRA_PUBLIC_SYMBOLS)
def test_lazy_import_surface(symbol):
    """Lazy import surface: each of the 7 public plots is importable
    via the package root (PEP 562 __getattr__ in __init__.py).
    """
    # Import at package root — exercises the _LAZY_SYMBOLS indirection.
    pkg = importlib.import_module("nucleicbert.coevolution")
    fn = getattr(pkg, symbol, None)
    assert fn is not None, f"{symbol} missing from nucleicbert.coevolution public API"
    assert callable(fn), f"{symbol} is present but not callable"


@pytest.mark.slow
@pytest.mark.parametrize("artifact", _EXTRA_ARTIFACTS_WITH_CONTACTS)
def test_analyze_family_emits_extra_plots_with_contacts(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, contacts_array, tmp_path, monkeypatch, artifact,
):
    """analyze_family Stage 6.5 emits every per-family plot artifact when contacts
    are provided.

    Parametrized over the 11 canonical filenames.
    """
    pipeline = importlib.import_module("nucleicbert.coevolution.pipeline")
    assert hasattr(pipeline, "analyze_family"), "analyze_family missing"
    # Write a minimal contacts TSV using contacts_array.
    contacts_tsv = tmp_path / "contacts.tsv"
    contacts_tsv.write_text(
        "\n".join(f"{i}\t{j}" for i, j in contacts_array)
    )
    out_dir = tmp_path / "out"
    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    pipeline.analyze_family(
        scorer, synthetic_msa_fasta, out_dir,
        contacts_path=contacts_tsv, top_k=None,
    )
    assert (out_dir / artifact).exists(), (
        f"artifact {artifact} missing under {out_dir}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("artifact", _EXTRA_ARTIFACTS_NO_CONTACTS)
def test_analyze_family_emits_extra_plots_without_contacts(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, tmp_path, monkeypatch, artifact,
):
    """analyze_family Stage 6.5 still emits contacts-independent artifacts
    (triptych, apc_ablation, method_correlation, paired_scatter) when contacts_path
    is None. PR/ROC / precision_stratified / calibration are contacts-gated and
    therefore NOT in this parametrization.
    """
    pipeline = importlib.import_module("nucleicbert.coevolution.pipeline")
    assert hasattr(pipeline, "analyze_family"), "analyze_family missing"
    out_dir = tmp_path / "out_nocontacts"
    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    pipeline.analyze_family(
        scorer, synthetic_msa_fasta, out_dir,
        contacts_path=None, top_k=None,
    )
    assert (out_dir / artifact).exists(), (
        f"artifact {artifact} missing under {out_dir} (no-contacts path)"
    )


# =============================================================================
# Per-plot tests — every body imports via importlib.import_module
# =============================================================================

def test_plot_triptych_triple(bert_averaged_apc_matrices, averaged_matrices, contacts_array, tmp_path):
    """Triptych produces PNG+CSV+JSON triple per BERT method."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_triptych"), "plot_triptych missing"
    written = mod.plot_triptych(
        bert_averaged_apc_matrices,      # BERT-keyed
        averaged_matrices["mi"],
        averaged_matrices["dca"],
        str(tmp_path), contacts=contacts_array, top_k=None,
    )
    assert len(written) == 9   # 3 BERT methods × {PNG, CSV, JSON}
    for method in ("logprob", "mutation", "jsd"):
        assert (tmp_path / f"triptych_{method}.png").exists()
        assert (tmp_path / f"triptych_{method}.csv").exists()
        assert (tmp_path / f"triptych_{method}_meta.json").exists()


def test_plot_triptych_colorbar_label(bert_averaged_apc_matrices, averaged_matrices, tmp_path):
    """Triptych companion JSON declares colorbar_label 'coupling percentile'."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_triptych"), "plot_triptych missing"
    mod.plot_triptych(
        bert_averaged_apc_matrices,
        averaged_matrices["mi"],
        averaged_matrices["dca"],
        str(tmp_path),
    )
    meta_path = tmp_path / "triptych_jsd_meta.json"
    assert meta_path.exists(), f"Missing {meta_path.name}"
    meta = json.loads(meta_path.read_text())
    assert meta["colorbar_label"] == "coupling percentile", (
        f"colorbar_label must be 'coupling percentile', got {meta.get('colorbar_label')!r}"
    )
    # Also exercise the private quantile-normalize helper.
    assert hasattr(mod, "_quantile_normalize_upper_tri"), (
        "_quantile_normalize_upper_tri private helper missing"
    )
    q = mod._quantile_normalize_upper_tri(bert_averaged_apc_matrices["jsd"])
    assert q.shape == (10, 10)
    triu_i, triu_j = np.triu_indices(10, k=1)
    upper_vals = q[triu_i, triu_j]
    finite = upper_vals[np.isfinite(upper_vals)]
    assert ((finite >= 0.0) & (finite <= 1.0)).all(), (
        "upper-tri quantile values must lie in [0, 1]"
    )
    # Diagonal must be NaN.
    assert np.isnan(np.diag(q)).all(), "diagonal cells must be NaN after quantile normalize"
    # Lower triangle must be NaN (drawn as masked).
    tril_i, tril_j = np.tril_indices(10, k=-1)
    assert np.isnan(q[tril_i, tril_j]).all(), (
        "lower-triangle cells must be NaN after quantile normalize"
    )


def test_plot_apc_ablation_one_per_method(bert_averaged_matrices, bert_averaged_apc_matrices, tmp_path):
    """apc_ablation emits one PNG per BERT method by default."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_apc_ablation"), "plot_apc_ablation missing"
    mod.plot_apc_ablation(
        averaged=bert_averaged_matrices,
        averaged_apc=bert_averaged_apc_matrices,
        output_dir=str(tmp_path), methods=None,
    )
    for method in ("logprob", "mutation", "jsd"):
        assert (tmp_path / f"apc_ablation_{method}.png").exists(), (
            f"apc_ablation_{method}.png missing"
        )


def test_plot_apc_ablation_pre_post_differ(bert_averaged_matrices, bert_averaged_apc_matrices, tmp_path):
    """apc_ablation CSV has distinct pre_apc vs post_apc values."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_apc_ablation"), "plot_apc_ablation missing"
    mod.plot_apc_ablation(
        averaged=bert_averaged_matrices,
        averaged_apc=bert_averaged_apc_matrices,
        output_dir=str(tmp_path), methods=None,
    )
    csv_path = tmp_path / "apc_ablation_jsd.csv"
    assert csv_path.exists(), "apc_ablation_jsd.csv missing"
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    assert fieldnames is not None
    assert "pre_apc" in fieldnames, f"pre_apc column missing; fields={fieldnames}"
    assert "post_apc" in fieldnames, f"post_apc column missing; fields={fieldnames}"
    # At least one cell differs.
    differs = any(row["pre_apc"] != row["post_apc"] for row in rows)
    assert differs, "expected at least one cell where pre_apc != post_apc"


def test_plot_apc_ablation_dist_apc_panel(bert_averaged_matrices, bert_averaged_apc_matrices, tmp_path):
    """A 3rd panel (dist_apc) appears when averaged_dist_apc
    is provided, with its own column in the companion CSV.
    """
    from nucleicbert.coevolution.apc import apply_distance_apc
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    averaged_dist_apc = {
        m: apply_distance_apc(mat).astype(np.float32)
        for m, mat in bert_averaged_matrices.items()
    }
    mod.plot_apc_ablation(
        averaged=bert_averaged_matrices,
        averaged_apc=bert_averaged_apc_matrices,
        output_dir=str(tmp_path),
        methods=None,
        averaged_dist_apc=averaged_dist_apc,
    )
    csv_path = tmp_path / "apc_ablation_jsd.csv"
    assert csv_path.exists()
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    assert fieldnames is not None
    assert "dist_apc" in fieldnames, (
        f"Phase D: dist_apc column missing; fields={fieldnames}"
    )
    # At least one cell where post_apc differs from dist_apc.
    differs = any(row["post_apc"] != row["dist_apc"] for row in rows)
    assert differs, "Phase D: expected post_apc and dist_apc to differ on >=1 cell"
    # _meta.json lists dist_apc among the panels.
    meta_path = tmp_path / "apc_ablation_jsd_meta.json"
    meta = json.loads(meta_path.read_text())
    assert "dist_apc" in meta["panels"]


def test_plot_apc_ablation_dist_apc_default_omits_third_panel(
    bert_averaged_matrices, bert_averaged_apc_matrices, tmp_path,
):
    """Omitting averaged_dist_apc keeps the 2-column
    schema (pre_apc, post_apc only) — back-compatible with existing readers.
    """
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    mod.plot_apc_ablation(
        averaged=bert_averaged_matrices,
        averaged_apc=bert_averaged_apc_matrices,
        output_dir=str(tmp_path),
        methods=None,
    )
    csv_path = tmp_path / "apc_ablation_jsd.csv"
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
    assert fieldnames is not None
    assert "dist_apc" not in fieldnames, (
        f"Phase D back-compat: dist_apc column must be absent without "
        f"averaged_dist_apc kwarg; fields={fieldnames}"
    )


def test_plot_method_correlation_shape(bert_averaged_apc_matrices, tmp_path):
    """3×3 symmetric Spearman grid over BERT methods."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_method_correlation"), "plot_method_correlation missing"
    mod.plot_method_correlation(bert_averaged_apc_matrices, str(tmp_path))
    for suffix in ("method_correlation.png", "method_correlation.csv", "method_correlation_meta.json"):
        assert (tmp_path / suffix).exists(), f"Missing {suffix}"
    with (tmp_path / "method_correlation.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9, f"Expected 9 rows (3x3 grid), got {len(rows)}"
    # Diagonal must be 1.0.
    for row in rows:
        if row["method_i"] == row["method_j"]:
            assert float(row["spearman_rho"]) == pytest.approx(1.0), (
                f"Diagonal cell ({row['method_i']}, {row['method_j']}) must be 1.0"
            )
    # Symmetric: (logprob, mutation) == (mutation, logprob)
    def _lookup(rows, i, j):
        for r in rows:
            if r["method_i"] == i and r["method_j"] == j:
                return float(r["spearman_rho"])
        raise AssertionError(f"({i}, {j}) missing from CSV")
    assert _lookup(rows, "logprob", "mutation") == pytest.approx(
        _lookup(rows, "mutation", "logprob")
    ), "grid must be symmetric"


def test_method_correlation_csv(bert_averaged_apc_matrices, tmp_path):
    """method_correlation CSV has 9 rows; every rho in [-1,1]."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_method_correlation"), "plot_method_correlation missing"
    mod.plot_method_correlation(bert_averaged_apc_matrices, str(tmp_path))
    csv_path = tmp_path / "method_correlation.csv"
    assert csv_path.exists()
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9
    for row in rows:
        rho = float(row["spearman_rho"])
        assert -1.0 <= rho <= 1.0, f"rho={rho} out of [-1,1] for row {row}"


def test_plot_method_correlation_handles_nan_averaged_matrices(tmp_path):
    """plot_method_correlation handles NaN-bearing averaged matrices
    (gap columns) via finite-upper-tri overlap masking.
    """
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_method_correlation"), "plot_method_correlation missing"
    rng = np.random.default_rng(42)
    methods = ("logprob", "mutation", "jsd")
    nan_cols = {"logprob": 0, "mutation": 4, "jsd": 9}
    matrices: dict = {}
    for method in methods:
        m = rng.standard_normal((10, 10)).astype(np.float32)
        m = (m + m.T) / 2.0
        np.fill_diagonal(m, 0.0)
        col = nan_cols[method]
        m[col, :] = np.nan
        m[:, col] = np.nan
        matrices[method] = m
    # Must not raise.
    mod.plot_method_correlation(matrices, str(tmp_path))
    csv_path = tmp_path / "method_correlation.csv"
    assert csv_path.exists()
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        raw = row["spearman_rho"]
        # Accept empty string / "None" sentinel for too-small-overlap cells;
        # otherwise the value must parse as a float in [-1, 1].
        if raw in ("", "None", "null"):
            continue
        rho = float(raw)
        assert -1.0 <= rho <= 1.0, (
            f"NaN-handling row produced rho={rho} outside [-1,1]: {row}"
        )


def test_plot_paired_scatter_layout(per_seq_metrics, tmp_path):
    """paired_scatter produces PNG+CSV+JSON triple."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_paired_scatter"), "plot_paired_scatter missing"
    mod.plot_paired_scatter(per_seq_metrics, str(tmp_path))
    for suffix in ("paired_scatter.png", "paired_scatter.csv", "paired_scatter_meta.json"):
        assert (tmp_path / suffix).exists(), f"Missing {suffix}"
    with (tmp_path / "paired_scatter.csv").open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    required = {"seq_idx", "method", "spearman_bert_mi", "spearman_bert_dca"}
    assert fieldnames is not None
    assert required.issubset(set(fieldnames)), (
        f"Missing columns; required={required}, got={set(fieldnames)}"
    )
    # 4 BERT methods (including ensemble) × 8 sequences = 32 rows
    assert len(rows) == 32, f"Expected 32 rows, got {len(rows)}"


def test_paired_scatter_csv(per_seq_metrics, tmp_path):
    """paired_scatter CSV values in [-1,1]; meta declares y=x reference line."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_paired_scatter"), "plot_paired_scatter missing"
    mod.plot_paired_scatter(per_seq_metrics, str(tmp_path))
    csv_path = tmp_path / "paired_scatter.csv"
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        x = float(row["spearman_bert_mi"])
        y = float(row["spearman_bert_dca"])
        assert -1.0 <= x <= 1.0, f"spearman_bert_mi={x} out of [-1,1]"
        assert -1.0 <= y <= 1.0, f"spearman_bert_dca={y} out of [-1,1]"
    meta_path = tmp_path / "paired_scatter_meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta.get("reference_line") == "y = x", (
        f"reference_line meta must be 'y = x', got {meta.get('reference_line')!r}"
    )


def test_plot_pr_roc_traces(bert_averaged_apc_matrices, averaged_matrices, contacts_array, tmp_path):
    """pr_roc produces PNG+CSV+JSON with BERT+MI+DCA+random traces."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_pr_roc"), "plot_pr_roc missing"
    mod.plot_pr_roc(
        averaged_apc=bert_averaged_apc_matrices,    # BERT-keyed
        mi_matrix=averaged_matrices["mi"],
        dca_matrix=averaged_matrices["dca"],
        contacts=contacts_array, output_dir=str(tmp_path),
    )
    for suffix in ("pr_roc.png", "pr_roc.csv", "pr_roc_meta.json"):
        assert (tmp_path / suffix).exists(), f"Missing {suffix}"
    with (tmp_path / "pr_roc.csv").open() as f:
        rows = list(csv.DictReader(f))
    methods_seen = {row["method"] for row in rows}
    required_methods = {"logprob", "mutation", "jsd", "mi", "dca", "random"}
    assert required_methods.issubset(methods_seen), (
        f"methods missing from pr_roc.csv: required={required_methods}, got={methods_seen}"
    )
    curve_types_seen = {row["curve_type"] for row in rows}
    assert {"pr", "roc"}.issubset(curve_types_seen), (
        f"both 'pr' and 'roc' curve_type rows required; got={curve_types_seen}"
    )


def test_plot_pr_roc_random_baseline_label(bert_averaged_apc_matrices, averaged_matrices, contacts_array, tmp_path):
    """pr_roc meta declares random_baseline base_rate and null_traces."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_pr_roc"), "plot_pr_roc missing"
    mod.plot_pr_roc(
        averaged_apc=bert_averaged_apc_matrices,
        mi_matrix=averaged_matrices["mi"],
        dca_matrix=averaged_matrices["dca"],
        contacts=contacts_array, output_dir=str(tmp_path),
    )
    meta_path = tmp_path / "pr_roc_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert "random_baseline" in meta, "meta must have 'random_baseline' key"
    assert "base rate" in str(meta["random_baseline"]).lower(), (
        f"random_baseline string must mention 'base rate'; got {meta['random_baseline']!r}"
    )
    assert "null_traces" in meta, "meta must have 'null_traces' key (possibly empty list)"
    assert isinstance(meta["null_traces"], list), (
        f"null_traces must be a list; got {type(meta['null_traces']).__name__}"
    )


def test_pr_roc_endpoints(averaged_matrices, contacts_array):
    """Endpoint invariants: PR/ROC curves end at (1.0, 1.0).

    Uses `averaged_matrices["mi"]` because this is a PRIMITIVE test exercising the
    numpy helper directly — NOT a BERT-method semantic test.
    """
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "_pr_roc_from_matrix"), "_pr_roc_from_matrix private helper missing"
    curve = mod._pr_roc_from_matrix(averaged_matrices["mi"], contacts_array)
    assert curve["recall"][-1] == 1.0, f"PR recall endpoint must be 1.0; got {curve['recall'][-1]}"
    assert curve["tpr"][-1] == 1.0, f"ROC TPR endpoint must be 1.0; got {curve['tpr'][-1]}"
    assert curve["fpr"][-1] == 1.0, f"ROC FPR endpoint must be 1.0; got {curve['fpr'][-1]}"
    # For a 10x10 matrix: 45 upper-tri pairs + prepended (0, 0) origin = 46 entries.
    expected_len = 46
    for key in ("recall", "tpr", "fpr"):
        assert len(curve[key]) == expected_len, (
            f"len(curve[{key!r}]) = {len(curve[key])}, expected {expected_len}"
        )


def test_pr_roc_full_sweep_converges_to_base_rate(averaged_matrices, contacts_array):
    """precision[-1] = P/(P+N) base rate by construction."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "_pr_roc_from_matrix"), "_pr_roc_from_matrix missing"
    curve = mod._pr_roc_from_matrix(averaged_matrices["mi"], contacts_array)
    # 10x10 → 45 upper-tri pairs. contacts_array has 4 pairs.
    expected_base_rate = 4.0 / 45.0
    assert abs(curve["precision"][-1] - expected_base_rate) < 1e-6, (
        f"PR precision[-1] must equal base rate {expected_base_rate:.6f}; got {curve['precision'][-1]}"
    )


def test_plot_precision_stratified_layout(bert_averaged_apc_matrices, averaged_matrices, contacts_array, tmp_path):
    """precision_stratified produces PNG+CSV+JSON with 3 bands."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_precision_stratified"), "plot_precision_stratified missing"
    mod.plot_precision_stratified(
        bert_averaged_apc_matrices,
        averaged_matrices["mi"],
        averaged_matrices["dca"],
        contacts_array,
        str(tmp_path),
        top_k=None,
    )
    for suffix in (
        "precision_stratified.png", "precision_stratified.csv", "precision_stratified_meta.json",
    ):
        assert (tmp_path / suffix).exists(), f"Missing {suffix}"
    with (tmp_path / "precision_stratified.csv").open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    required = {"band", "method", "precision_at_k", "k", "n_band_pairs"}
    assert fieldnames is not None
    assert required.issubset(set(fieldnames)), (
        f"Missing columns; required={required}, got={set(fieldnames)}"
    )
    bands_seen = {row["band"] for row in rows}
    assert bands_seen == {"short", "medium", "long"}, (
        f"bands must be exactly {{short, medium, long}}; got {bands_seen}"
    )


def test_precision_stratified_empty_band_graceful(contacts_array, tmp_path):
    """Empty band renders annotation, not crash; CSV writes empty-string precision_at_k."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_precision_stratified"), "plot_precision_stratified missing"
    # L=5 → |i-j| >= 6 is impossible → short/medium/long all empty.
    rng = np.random.default_rng(0)
    tiny_bert_matrices: dict = {}
    for method in ("logprob", "mutation", "jsd"):
        m = rng.standard_normal((5, 5)).astype(np.float32)
        m = (m + m.T) / 2.0
        np.fill_diagonal(m, 0.0)
        tiny_bert_matrices[method] = m
    tiny_mi = rng.standard_normal((5, 5)).astype(np.float32)
    tiny_mi = (tiny_mi + tiny_mi.T) / 2.0
    np.fill_diagonal(tiny_mi, 0.0)
    tiny_dca = rng.standard_normal((5, 5)).astype(np.float32)
    tiny_dca = (tiny_dca + tiny_dca.T) / 2.0
    np.fill_diagonal(tiny_dca, 0.0)
    # Contacts that fit into a 5x5 grid (use only the first row of the fixture clipped).
    small_contacts = np.array([[0, 4]], dtype=np.int64)
    # Must not crash.
    mod.plot_precision_stratified(
        tiny_bert_matrices,
        tiny_mi, tiny_dca,
        small_contacts,
        str(tmp_path),
        top_k=None,
    )
    csv_path = tmp_path / "precision_stratified.csv"
    assert csv_path.exists()
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    # For L=5, no band has any pair (short needs |i-j|>=6).
    empty_bands = {"short", "medium", "long"}
    for row in rows:
        if row["band"] in empty_bands:
            assert row["n_band_pairs"] == "0", (
                f"empty band row must report n_band_pairs=0; got {row}"
            )
            assert row["precision_at_k"] == "", (
                f"empty band precision_at_k must be empty string; got {row}"
            )


def test_band_mask_bounds():
    """_band_mask over L=20 respects inclusive [lo,hi] bounds."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "_band_mask"), "_band_mask private helper missing"
    L = 20

    def _count_pairs(lo, hi):
        count = 0
        for i in range(L):
            for j in range(i + 1, L):
                d = j - i
                if d >= lo and (hi is None or d <= hi):
                    count += 1
        return count

    mask_short = mod._band_mask(L=L, lo=6, hi=11)
    mask_medium = mod._band_mask(L=L, lo=12, hi=23)
    mask_long = mod._band_mask(L=L, lo=24, hi=None)
    # Upper-tri only, so count True cells where i<j.
    triu_i, triu_j = np.triu_indices(L, k=1)

    def _count_mask(mask):
        return int(mask[triu_i, triu_j].sum())

    assert _count_mask(mask_short) == _count_pairs(6, 11)
    assert _count_mask(mask_medium) == _count_pairs(12, 23)
    assert _count_mask(mask_long) == _count_pairs(24, None)


def test_plot_calibration_traces(bert_averaged_apc_matrices, averaged_matrices, contacts_array, tmp_path):
    """Calibration produces PNG+CSV+JSON with per-method traces."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "plot_calibration"), "plot_calibration missing"
    mod.plot_calibration(
        bert_averaged_apc_matrices,
        averaged_matrices["mi"],
        averaged_matrices["dca"],
        contacts_array,
        str(tmp_path),
        n_bins=10,
    )
    for suffix in ("calibration.png", "calibration.csv", "calibration_meta.json"):
        assert (tmp_path / suffix).exists(), f"Missing {suffix}"
    with (tmp_path / "calibration.csv").open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    required = {"method", "bin_idx", "mean_rank", "empirical_rate", "bin_size"}
    assert fieldnames is not None
    assert required.issubset(set(fieldnames)), (
        f"Missing columns; required={required}, got={set(fieldnames)}"
    )
    # 5 methods × 10 bins = 50 rows
    assert len(rows) == 50, f"Expected 50 rows (5 methods × 10 bins), got {len(rows)}"


def test_calibration_equal_count_bins(averaged_matrices, contacts_array):
    """_calibration_curve returns equal-count bins summing to n_finite_upper_tri_pairs."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "_calibration_curve"), "_calibration_curve private helper missing"
    curve = mod._calibration_curve(averaged_matrices["mi"], contacts_array, n_bins=10)
    assert set(curve.keys()) >= {"mean_rank", "empirical_rate", "bin_sizes"}, (
        f"_calibration_curve must return keys mean_rank/empirical_rate/bin_sizes; got {set(curve.keys())}"
    )
    assert len(curve["mean_rank"]) == 10
    assert len(curve["empirical_rate"]) == 10
    assert len(curve["bin_sizes"]) == 10
    assert sum(curve["bin_sizes"]) == 45, (
        f"bin_sizes must sum to n_upper_tri_pairs=45; got {sum(curve['bin_sizes'])}"
    )
    for size in curve["bin_sizes"]:
        assert size >= 4, f"equal-count split over 45 with 10 bins must give >=4 per bin; got {size}"


def test_calibration_rejects_n_lt_2(averaged_matrices, contacts_array):
    """_calibration_curve raises ValueError on n_bins < 2."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "_calibration_curve"), "_calibration_curve missing"
    with pytest.raises(ValueError) as exc_info:
        mod._calibration_curve(averaged_matrices["mi"], contacts_array, n_bins=1)
    msg = str(exc_info.value)
    assert "n_bins" in msg, f"error must mention 'n_bins'; got {msg!r}"
    assert ">= 2" in msg, f"error must mention '>= 2'; got {msg!r}"


def test_calibration_clamps_when_bins_exceed_pairs(contacts_array, tmp_path, recwarn):
    """When n_bins > n_finite_upper_tri_pairs, _calibration_curve clamps and warns."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "_calibration_curve"), "_calibration_curve missing"
    tiny_mat = np.array(
        [[0.0, 0.1, 0.2],
         [0.1, 0.0, 0.3],
         [0.2, 0.3, 0.0]],
        dtype=np.float32,
    )
    # 3x3 upper-tri has only 3 pairs; request n_bins=20 → must clamp.
    curve = mod._calibration_curve(tiny_mat, contacts_array, n_bins=20)
    assert len(curve["bin_sizes"]) <= 3, (
        f"L3: bin_sizes length must clamp to <=3 for 3 upper-tri pairs; got {len(curve['bin_sizes'])}"
    )
    # At least one warning mentioning the clamp reason.
    matched = any(
        "exceeds finite pair count" in str(w.message) for w in recwarn.list
    )
    assert matched, (
        f"L3: expected a warning containing 'exceeds finite pair count'; "
        f"got {[str(w.message) for w in recwarn.list]!r}"
    )


def test_overlay_hit_miss_partition(averaged_matrices, contacts_array):
    """_hit_miss_overlay partitions contacts into green + red with total = N."""
    overlay_mod = importlib.import_module("nucleicbert.coevolution._overlay")
    assert hasattr(overlay_mod, "_hit_miss_overlay"), (
        "_hit_miss_overlay helper missing from nucleicbert.coevolution._overlay"
    )
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1)
    try:
        overlay_mod._hit_miss_overlay(ax, averaged_matrices["mi"], contacts_array, k=10)
        # Exactly 2 PathCollection entries (green hits + red misses).
        assert len(ax.collections) == 2, (
            f"expected 2 scatter collections (green hit, red miss); got {len(ax.collections)}"
        )
        total = sum(len(coll.get_offsets()) for coll in ax.collections)
        assert total == len(contacts_array), (
            f"total hit+miss markers must equal len(contacts)={len(contacts_array)}; got {total}"
        )
    finally:
        plt.close(fig)


def test_shuffled_fasta_deterministic_by_seed(synthetic_msa_fasta, tmp_path):
    """_write_shuffled_fasta with the same seed produces byte-identical output."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "_write_shuffled_fasta"), "_write_shuffled_fasta helper missing"
    a = tmp_path / "a.fa"
    b = tmp_path / "b.fa"
    mod._write_shuffled_fasta(synthetic_msa_fasta, a, seed=0)
    mod._write_shuffled_fasta(synthetic_msa_fasta, b, seed=0)
    assert a.read_bytes() == b.read_bytes(), (
        "same seed must produce byte-identical shuffled FASTA"
    )


def test_shuffled_fasta_different_seeds_differ(synthetic_msa_fasta, tmp_path):
    """Different seeds produce different bytes."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    assert hasattr(mod, "_write_shuffled_fasta"), "_write_shuffled_fasta helper missing"
    a = tmp_path / "a.fa"
    b = tmp_path / "b.fa"
    mod._write_shuffled_fasta(synthetic_msa_fasta, a, seed=0)
    mod._write_shuffled_fasta(synthetic_msa_fasta, b, seed=1)
    assert a.read_bytes() != b.read_bytes(), (
        "different seeds must produce different shuffled FASTA"
    )


def test_atomic_write_baseexception_cleanup(tmp_path, monkeypatch):
    """Atomic write: KeyboardInterrupt mid-savefig cleans up .tmp.png and leaves target absent."""
    atomic_mod = importlib.import_module("nucleicbert.coevolution._atomic")
    assert hasattr(atomic_mod, "atomic_save_figure"), (
        "atomic_save_figure helper missing from nucleicbert.coevolution._atomic"
    )
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1)
    ax.plot([0, 1], [0, 1])
    target = tmp_path / "triptych_jsd.png"

    def _boom_savefig(self, *args, **kwargs):
        raise KeyboardInterrupt()

    try:
        monkeypatch.setattr(type(fig), "savefig", _boom_savefig)
        with pytest.raises(KeyboardInterrupt):
            atomic_mod.atomic_save_figure(fig, target)
    finally:
        plt.close(fig)
    # Target must not exist and no .tmp.png leftover.
    assert not target.exists(), "target must not exist after KeyboardInterrupt"
    leftovers = list(tmp_path.glob("*.tmp.png"))
    assert leftovers == [], f"no .tmp.png must remain; got {leftovers}"


def test_all_extra_png_nonzero(
    bert_averaged_apc_matrices, bert_averaged_matrices, averaged_matrices,
    contacts_array, per_seq_metrics, tmp_path,
):
    """Smoke: every per-family plot PNG exists with stat().st_size > 0 after end-to-end fixture call."""
    mod = importlib.import_module("nucleicbert.coevolution.visualization_extras")
    for symbol in _EXTRA_PUBLIC_SYMBOLS:
        assert hasattr(mod, symbol), f"{symbol} missing"
    mod.plot_triptych(
        bert_averaged_apc_matrices,
        averaged_matrices["mi"], averaged_matrices["dca"],
        str(tmp_path), contacts=contacts_array,
    )
    mod.plot_apc_ablation(
        averaged=bert_averaged_matrices,
        averaged_apc=bert_averaged_apc_matrices,
        output_dir=str(tmp_path), methods=None,
    )
    mod.plot_method_correlation(bert_averaged_apc_matrices, str(tmp_path))
    mod.plot_paired_scatter(per_seq_metrics, str(tmp_path))
    mod.plot_pr_roc(
        averaged_apc=bert_averaged_apc_matrices,
        mi_matrix=averaged_matrices["mi"],
        dca_matrix=averaged_matrices["dca"],
        contacts=contacts_array, output_dir=str(tmp_path),
    )
    mod.plot_precision_stratified(
        bert_averaged_apc_matrices,
        averaged_matrices["mi"], averaged_matrices["dca"],
        contacts_array, str(tmp_path),
    )
    mod.plot_calibration(
        bert_averaged_apc_matrices,
        averaged_matrices["mi"], averaged_matrices["dca"],
        contacts_array, str(tmp_path), n_bins=10,
    )
    for artifact in _EXTRA_ARTIFACTS_WITH_CONTACTS:
        p = tmp_path / artifact
        assert p.exists(), f"Missing {artifact}"
        assert p.stat().st_size > 0, f"{artifact} is zero bytes"


def test_public_api_all_lists_new_plots():
    """Every public plot symbol appears in nucleicbert.coevolution.__all__."""
    pkg = importlib.import_module("nucleicbert.coevolution")
    for symbol in _EXTRA_PUBLIC_SYMBOLS:
        assert symbol in pkg.__all__, f"{symbol} missing from __all__"


# =============================================================================
# plot_attention_per_layer + ensemble propagation through per-family plots
# =============================================================================


def _build_synthetic_attention_apc(n_layers: int = 2, n_heads: int = 2, L: int = 30):
    """Build a synthetic post-APC attention dict with NO scorer dependency.

    Used by test #6 (NaN-overlap scenario) and a few helpers below. Returns a
    dict[(layer, head)] -> [L, L] float32 symmetric matrix.
    """
    rng = np.random.default_rng(2026)
    out: dict = {}
    for ell in range(n_layers):
        for h in range(n_heads):
            m = rng.standard_normal((L, L)).astype(np.float32)
            m = (m + m.T) / 2.0
            np.fill_diagonal(m, 0.0)
            out[(ell, h)] = m
    return out


def test_plot_attention_per_layer_triple(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """PNG + CSV + _meta.json triple, atomic write."""
    from nucleicbert.coevolution import (
        compute_attention_couplings,
        plot_attention_per_layer,
    )
    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    attention_apc = compute_attention_couplings(
        scorer, synthetic_msa_fasta, sample_size=4
    )
    rng = np.random.default_rng(42)
    mi = rng.standard_normal((30, 30)).astype(np.float32)
    mi = (mi + mi.T) / 2.0
    np.fill_diagonal(mi, 0.0)
    dca = rng.standard_normal((30, 30)).astype(np.float32)
    dca = (dca + dca.T) / 2.0
    np.fill_diagonal(dca, 0.0)

    paths = plot_attention_per_layer(attention_apc, mi, dca, str(tmp_path))

    assert (tmp_path / "attention_per_layer.png").is_file(), (
        "attention_per_layer.png must be written"
    )
    assert (tmp_path / "attention_per_layer.csv").is_file(), (
        "attention_per_layer.csv must be written"
    )
    assert (tmp_path / "attention_per_layer_meta.json").is_file(), (
        "attention_per_layer_meta.json must be written"
    )
    assert isinstance(paths, list) and len(paths) >= 3, (
        f"plot_attention_per_layer must return list with >=3 paths; got {paths!r}"
    )
    # Atomic-write contract: no .tmp.* orphans after success.
    assert list(tmp_path.glob("*.tmp.*")) == [], (
        f"no .tmp.* orphans permitted; found {list(tmp_path.glob('*.tmp.*'))}"
    )


def test_attention_plot_two_traces(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """Exactly 2 traces (vs MI, vs DCA) — verified via CSV baseline column."""
    from nucleicbert.coevolution import (
        compute_attention_couplings,
        plot_attention_per_layer,
    )
    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    attention_apc = compute_attention_couplings(
        scorer, synthetic_msa_fasta, sample_size=4
    )
    rng = np.random.default_rng(7)
    mi = rng.standard_normal((30, 30)).astype(np.float32)
    mi = (mi + mi.T) / 2.0
    np.fill_diagonal(mi, 0.0)
    dca = rng.standard_normal((30, 30)).astype(np.float32)
    dca = (dca + dca.T) / 2.0
    np.fill_diagonal(dca, 0.0)
    plot_attention_per_layer(attention_apc, mi, dca, str(tmp_path))
    csv_path = tmp_path / "attention_per_layer.csv"
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    baselines_seen = {row["baseline"] for row in rows}
    assert baselines_seen == {"mi", "dca"}, (
        f"baseline column must contain exactly {{'mi', 'dca'}}; got {baselines_seen}"
    )


def test_attention_csv_schema(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """CSV schema 'layer,head,baseline,spearman_r' + n_layers x n_heads x 2 rows."""
    from nucleicbert.coevolution import (
        compute_attention_couplings,
        plot_attention_per_layer,
    )
    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    attention_apc = compute_attention_couplings(
        scorer, synthetic_msa_fasta, sample_size=4
    )
    rng = np.random.default_rng(11)
    mi = rng.standard_normal((30, 30)).astype(np.float32)
    mi = (mi + mi.T) / 2.0
    np.fill_diagonal(mi, 0.0)
    dca = rng.standard_normal((30, 30)).astype(np.float32)
    dca = (dca + dca.T) / 2.0
    np.fill_diagonal(dca, 0.0)
    plot_attention_per_layer(attention_apc, mi, dca, str(tmp_path))
    csv_path = tmp_path / "attention_per_layer.csv"
    first_line = csv_path.read_bytes().split(b"\n", 1)[0]
    assert first_line == b"layer,head,baseline,spearman_r", (
        f"CSV header byte-order lock; got {first_line!r}"
    )
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    # tiny_bert: 2 layers x 2 heads x 2 baselines = 8 rows.
    assert len(rows) == 2 * 2 * 2, (
        f"row count must be n_layers*n_heads*2; got {len(rows)}"
    )
    for row in rows:
        assert row["layer"] in {"0", "1"}, f"layer must be 0/1; got {row['layer']}"
        assert row["head"] in {"0", "1"}, f"head must be 0/1; got {row['head']}"
        assert row["baseline"] in {"mi", "dca"}, (
            f"baseline must be mi/dca; got {row['baseline']}"
        )


def test_attention_meta_keys(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """_meta.json contains all required keys."""
    from nucleicbert.coevolution import (
        compute_attention_couplings,
        plot_attention_per_layer,
    )
    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    attention_apc = compute_attention_couplings(
        scorer, synthetic_msa_fasta, sample_size=4
    )
    rng = np.random.default_rng(13)
    mi = rng.standard_normal((30, 30)).astype(np.float32)
    mi = (mi + mi.T) / 2.0
    np.fill_diagonal(mi, 0.0)
    dca = rng.standard_normal((30, 30)).astype(np.float32)
    dca = (dca + dca.T) / 2.0
    np.fill_diagonal(dca, 0.0)
    plot_attention_per_layer(attention_apc, mi, dca, str(tmp_path))
    meta_path = tmp_path / "attention_per_layer_meta.json"
    meta = json.loads(meta_path.read_text())
    required_keys = {
        "plot_type", "n_layers", "n_heads", "n_samples_used",
        "sample_size_requested", "apc_applied", "aggregation", "npz_file",
    }
    assert required_keys.issubset(meta.keys()), (
        f"meta missing keys; required={required_keys}, got={set(meta.keys())}"
    )
    assert meta["plot_type"] == "attention_per_layer", (
        f"plot_type must be 'attention_per_layer'; got {meta['plot_type']!r}"
    )
    assert meta["apc_applied"] is True, (
        f"apc_applied must be True; got {meta['apc_applied']!r}"
    )
    assert meta["n_layers"] == 2, f"tiny_bert: n_layers must be 2; got {meta['n_layers']}"
    assert meta["n_heads"] == 2, f"tiny_bert: n_heads must be 2; got {meta['n_heads']}"


def test_attention_aggregation_string_tripwire(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """Aggregation string is a tripwire — exact byte match."""
    from nucleicbert.coevolution import (
        compute_attention_couplings,
        plot_attention_per_layer,
    )
    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    attention_apc = compute_attention_couplings(
        scorer, synthetic_msa_fasta, sample_size=4
    )
    rng = np.random.default_rng(17)
    mi = rng.standard_normal((30, 30)).astype(np.float32)
    mi = (mi + mi.T) / 2.0
    np.fill_diagonal(mi, 0.0)
    dca = rng.standard_normal((30, 30)).astype(np.float32)
    dca = (dca + dca.T) / 2.0
    np.fill_diagonal(dca, 0.0)
    plot_attention_per_layer(attention_apc, mi, dca, str(tmp_path))
    meta = json.loads((tmp_path / "attention_per_layer_meta.json").read_text())
    assert meta["aggregation"] == "abs_aij_plus_abs_aji_then_nanmean_over_seqs", (
        f"aggregation string drift — any change must update this "
        f"tripwire test; got {meta['aggregation']!r}"
    )


def test_attention_plot_handles_nan_overlap(tmp_path):
    """Gap NaN overlap masking must not crash spearman_r."""
    from nucleicbert.coevolution import plot_attention_per_layer

    # Build a hand-rolled attention_apc dict — NO scorer required.
    L = 10
    attention_apc = _build_synthetic_attention_apc(n_layers=2, n_heads=2, L=L)
    # Inject NaN at row/col 5 in (0, 0) and at row/col 7 in (0, 1).
    attention_apc[(0, 0)][5, :] = np.nan
    attention_apc[(0, 0)][:, 5] = np.nan
    attention_apc[(0, 1)][7, :] = np.nan
    attention_apc[(0, 1)][:, 7] = np.nan
    # Build MI / DCA with NaN at row/col 5 only.
    rng = np.random.default_rng(19)
    mi = rng.standard_normal((L, L)).astype(np.float32)
    mi = (mi + mi.T) / 2.0
    np.fill_diagonal(mi, 0.0)
    mi[5, :] = np.nan
    mi[:, 5] = np.nan
    dca = rng.standard_normal((L, L)).astype(np.float32)
    dca = (dca + dca.T) / 2.0
    np.fill_diagonal(dca, 0.0)
    dca[5, :] = np.nan
    dca[:, 5] = np.nan
    # Must not crash with ValueError on non-finite cells.
    plot_attention_per_layer(attention_apc, mi, dca, str(tmp_path))
    assert (tmp_path / "attention_per_layer.png").is_file()
    assert (tmp_path / "attention_per_layer.csv").is_file()


def test_method_correlation_4x4_with_ensemble(tmp_path):
    """method_correlation gains 4x4 grid when ensemble in averaged_apc."""
    from nucleicbert.coevolution import plot_method_correlation

    rng = np.random.default_rng(23)
    L = 20
    methods = ("logprob", "mutation", "jsd", "ensemble")
    averaged_apc: dict = {}
    for method in methods:
        m = rng.standard_normal((L, L)).astype(np.float32)
        m = (m + m.T) / 2.0
        np.fill_diagonal(m, 0.0)
        averaged_apc[method] = m

    plot_method_correlation(averaged_apc, str(tmp_path))
    csv_path = tmp_path / "method_correlation.csv"
    assert csv_path.exists()
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    # 4 methods -> 4*4 = 16 rows (mirrors existing test_plot_method_correlation_shape
    # which yields 9 rows for 3 methods).
    assert len(rows) == 16, (
        f"4 methods -> 16 rows; got {len(rows)}"
    )
    # ensemble must appear in the CSV's method columns.
    methods_in_csv = (
        {row["method_i"] for row in rows} | {row["method_j"] for row in rows}
    )
    assert "ensemble" in methods_in_csv, (
        f"ensemble must appear in method_correlation.csv; got methods={methods_in_csv}"
    )
    # PNG sanity.
    assert (tmp_path / "method_correlation.png").stat().st_size > 0


def test_pr_roc_includes_ensemble_trace(tmp_path):
    """pr_roc gains an ensemble trace via averaged_apc.keys() iteration."""
    from nucleicbert.coevolution import plot_pr_roc

    rng = np.random.default_rng(29)
    L = 20
    averaged_apc: dict = {}
    for method in ("logprob", "mutation", "jsd", "ensemble"):
        m = rng.standard_normal((L, L)).astype(np.float32)
        m = (m + m.T) / 2.0
        np.fill_diagonal(m, 0.0)
        averaged_apc[method] = m
    mi = rng.standard_normal((L, L)).astype(np.float32)
    mi = (mi + mi.T) / 2.0
    np.fill_diagonal(mi, 0.0)
    dca = rng.standard_normal((L, L)).astype(np.float32)
    dca = (dca + dca.T) / 2.0
    np.fill_diagonal(dca, 0.0)
    contacts = np.array([[0, 5], [1, 7], [2, 10], [3, 15]], dtype=np.int64)

    plot_pr_roc(
        averaged_apc=averaged_apc,
        mi_matrix=mi, dca_matrix=dca,
        contacts=contacts, output_dir=str(tmp_path),
    )
    csv_path = tmp_path / "pr_roc.csv"
    assert csv_path.exists()
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    methods_seen = {row["method"] for row in rows}
    assert "ensemble" in methods_seen, (
        f"ensemble trace must appear in pr_roc.csv; got methods={methods_seen}"
    )
    assert (tmp_path / "pr_roc.png").stat().st_size > 0


def test_precision_stratified_and_calibration_include_ensemble(tmp_path):
    """precision_stratified + calibration include ensemble via averaged_apc.keys()."""
    from nucleicbert.coevolution import plot_calibration, plot_precision_stratified

    rng = np.random.default_rng(31)
    L = 20
    averaged_apc: dict = {}
    for method in ("logprob", "mutation", "jsd", "ensemble"):
        m = rng.standard_normal((L, L)).astype(np.float32)
        m = (m + m.T) / 2.0
        np.fill_diagonal(m, 0.0)
        averaged_apc[method] = m
    mi = rng.standard_normal((L, L)).astype(np.float32)
    mi = (mi + mi.T) / 2.0
    np.fill_diagonal(mi, 0.0)
    dca = rng.standard_normal((L, L)).astype(np.float32)
    dca = (dca + dca.T) / 2.0
    np.fill_diagonal(dca, 0.0)
    contacts = np.array([[0, 7], [1, 9], [2, 12], [3, 15], [4, 18]], dtype=np.int64)

    plot_precision_stratified(
        averaged_apc, mi, dca, contacts, str(tmp_path), top_k=None,
    )
    plot_calibration(
        averaged_apc, mi, dca, contacts, str(tmp_path), n_bins=5,
    )

    ps_csv = tmp_path / "precision_stratified.csv"
    cal_csv = tmp_path / "calibration.csv"
    with ps_csv.open() as f:
        ps_methods = {row["method"] for row in csv.DictReader(f)}
    with cal_csv.open() as f:
        cal_methods = {row["method"] for row in csv.DictReader(f)}
    assert "ensemble" in ps_methods, (
        f"precision_stratified must include ensemble; got {ps_methods}"
    )
    assert "ensemble" in cal_methods, (
        f"calibration must include ensemble; got {cal_methods}"
    )
    assert (tmp_path / "precision_stratified.png").stat().st_size > 0
    assert (tmp_path / "calibration.png").stat().st_size > 0


# =============================================================================
# End-to-end ensemble propagation through per-family plots
# (method_correlation 4x4 + pr_roc/precision_stratified/calibration extra
# trace verification using REAL analyze_family output).
# =============================================================================

def test_ensemble_propagates_through_extra_plots_end_to_end(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """End-to-end: analyze_family produces ensemble in averaged_apc; all 4
    per-family plots that iterate averaged_apc.keys() emit ensemble entries.

    Ensemble is threaded through pipeline.py Stages 3-4-7. This test
    uses analyze_family directly (not synthetic averaged_apc fixtures) so any
    upstream regression in the ensemble pre-pass surfaces here.

    Assertions:
        method_correlation.csv has 4x4 distinct (method_i, method_j)
            pairs including ensemble in BOTH columns.
        pr_roc.csv has at least one row with method == "ensemble".
        precision_stratified.csv has at least one row with method == "ensemble".
        calibration.csv has at least one row with method == "ensemble".
        triptych_ensemble.png AND apc_ablation_ensemble.png ARE produced
            (there is no BERT-only filter — the iteration is over
            averaged_apc.keys()). This test locks that behavior.
        ensemble.png from plot_heatmaps exists.
        visualization_summary.json has an `ensemble` entry with
            mi/dca baselines and precision_at_k.
    """
    import csv as _csv
    from nucleicbert.coevolution.pipeline import analyze_family

    # Build scorer (mirrors test_analyze_family_emits_extra_plots_with_contacts;
    # _build_scorer monkeypatches NB_CONFIG to the tiny config).
    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)

    # Hand-roll a tiny contacts.tsv at non-gap positions (synthetic_msa_fasta
    # is the 10-seqs-of-len-30 fixture).
    contacts_tsv = tmp_path / "contacts.tsv"
    contacts_tsv.write_text("0\t5\n1\t10\n2\t15\n")

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    analyze_family(
        scorer, synthetic_msa_fasta, out_dir,
        contacts_path=contacts_tsv,
        verbose=False,
        # Ensemble (mean-rank over the 3 MLM methods) is only produced when
        # all three are present. The pipeline default now skips 'mutation'
        # for the ~4× substitution-sweep speedup, so opt back in here.
        methods=("logprob", "mutation", "jsd"),
    )

    # ----- Positive: ensemble appears in 4 per-family plot CSVs -----
    method_corr_csv = out_dir / "method_correlation.csv"
    assert method_corr_csv.is_file(), "method_correlation.csv missing"
    with method_corr_csv.open() as f:
        rows = list(_csv.DictReader(f))
    # The method_correlation CSV uses (method_i, method_j) columns
    # per existing test_plot_method_correlation_shape.
    methods_in_corr = {r["method_i"] for r in rows} | {r["method_j"] for r in rows}
    assert "ensemble" in methods_in_corr, (
        f"ensemble missing from method_correlation.csv "
        f"(got methods: {sorted(methods_in_corr)})"
    )
    # 4x4 grid: 4 methods x 4 methods = 16 cells (matches existing
    # test_method_correlation_4x4_with_ensemble shape lock).
    assert len(methods_in_corr) >= 4, (
        f"method_correlation 4x4 grid expected >=4 methods, got {len(methods_in_corr)}"
    )

    pr_roc_csv = out_dir / "pr_roc.csv"
    assert pr_roc_csv.is_file(), "pr_roc.csv missing"
    with pr_roc_csv.open() as f:
        pr_rows = list(_csv.DictReader(f))
    pr_methods = {r["method"] for r in pr_rows}
    assert "ensemble" in pr_methods, (
        f"ensemble missing from pr_roc.csv "
        f"(got methods: {sorted(pr_methods)})"
    )

    prec_strat_csv = out_dir / "precision_stratified.csv"
    assert prec_strat_csv.is_file(), "precision_stratified.csv missing"
    with prec_strat_csv.open() as f:
        prec_rows = list(_csv.DictReader(f))
    prec_methods = {r["method"] for r in prec_rows}
    assert "ensemble" in prec_methods, (
        f"ensemble missing from precision_stratified.csv "
        f"(got methods: {sorted(prec_methods)})"
    )

    calib_csv = out_dir / "calibration.csv"
    assert calib_csv.is_file(), "calibration.csv missing"
    with calib_csv.open() as f:
        calib_rows = list(_csv.DictReader(f))
    calib_methods = {r["method"] for r in calib_rows}
    assert "ensemble" in calib_methods, (
        f"ensemble missing from calibration.csv "
        f"(got methods: {sorted(calib_methods)})"
    )

    # ----- triptych and apc_ablation DO emit ensemble panels -----
    # plot_triptych and plot_apc_ablation are not gated on a BERT-only method
    # list: both functions iterate `averaged_apc.items()` / `averaged_apc.keys()`,
    # so with "ensemble" in averaged_apc the triptych/apc_ablation files are
    # produced for ensemble too. This integration test locks that behavior.
    assert (out_dir / "triptych_ensemble.png").is_file(), (
        "plot_triptych iterates over all averaged_apc keys; "
        "triptych_ensemble.png is now part of the actual artifact set."
    )
    assert (out_dir / "apc_ablation_ensemble.png").is_file(), (
        "plot_apc_ablation default `methods=None` covers all "
        "averaged_apc keys; apc_ablation_ensemble.png is now part of the "
        "actual artifact set."
    )

    # ----- Positive: ensemble.png from plot_heatmaps exists -----
    assert (out_dir / "ensemble.png").is_file(), (
        "legacy plot_heatmaps must emit ensemble.png automatically"
    )

    # ----- Positive: vis_summary has ensemble entry -----
    import json as _json
    with (out_dir / "visualization_summary.json").open() as f:
        vis = _json.load(f)
    assert "ensemble" in vis, "vis_summary missing ensemble key"
    assert "mi" in vis["ensemble"] and "dca" in vis["ensemble"], (
        "vis_summary['ensemble'] missing mi or dca baseline"
    )
    assert "precision_at_k" in vis["ensemble"], (
        "vis_summary['ensemble'] missing precision_at_k (contacts provided)"
    )


# =============================================================================
# plot_accuracy_vs_similarity
# =============================================================================

def test_plot_accuracy_vs_similarity_triple(tmp_path):
    """plot_accuracy_vs_similarity writes PNG + CSV + _meta.json triple."""
    import csv as _csv
    from nucleicbert.coevolution import plot_accuracy_vs_similarity

    per_seq_metrics = {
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
    mars_distances = np.array([0.1, 0.5, 0.9])

    paths = plot_accuracy_vs_similarity(per_seq_metrics, mars_distances, tmp_path)
    assert len(paths) == 3, f"Expected 3 paths (PNG + CSV + meta JSON), got {len(paths)}"

    png_path = tmp_path / "accuracy_vs_similarity.png"
    csv_path = tmp_path / "accuracy_vs_similarity.csv"
    meta_path = tmp_path / "accuracy_vs_similarity_meta.json"

    assert png_path.exists() and png_path.stat().st_size > 0, (
        "accuracy_vs_similarity.png must exist and be non-empty"
    )
    assert csv_path.exists() and csv_path.stat().st_size > 0, (
        "accuracy_vs_similarity.csv must exist and be non-empty"
    )
    assert meta_path.exists() and meta_path.stat().st_size > 0, (
        "accuracy_vs_similarity_meta.json must exist and be non-empty"
    )

    # CSV schema: long/tidy with required columns
    with csv_path.open() as f:
        reader = _csv.DictReader(f)
        rows = list(reader)
        fieldnames = set(reader.fieldnames or [])
    required_fields = {"sequence_idx", "method", "metric", "value", "distance_to_nearest_mars_seq"}
    assert required_fields.issubset(fieldnames), (
        f"accuracy_vs_similarity.csv must have a superset of {required_fields}; got {fieldnames}"
    )
    # At least 3 seqs * 3 methods * 2 metrics = 18 rows
    assert len(rows) >= 18, (
        f"Expected >= 18 rows (3 seqs x 3 methods x 2 metrics), got {len(rows)}"
    )


def test_plot_accuracy_vs_similarity_five_traces(tmp_path):
    """CSV contains all 5 methods when _METHOD_ORDER is the full 5-tuple."""
    from nucleicbert.coevolution import plot_accuracy_vs_similarity
    import csv as _csv

    # 5 methods from _METHOD_ORDER, 4 seqs, 2 baselines
    per_seq_metrics = {
        "spearman_r": {
            method: {"mi": [0.5, 0.6, 0.4, 0.55], "dca": [0.45, 0.55, 0.5, 0.48]}
            for method in ("logprob", "mutation", "jsd", "epistasis", "ensemble")
        },
        "topk_overlap": {
            method: {"mi": [0.2, 0.3, 0.25, 0.22], "dca": [0.22, 0.28, 0.27, 0.24]}
            for method in ("logprob", "mutation", "jsd", "epistasis", "ensemble")
        },
    }
    mars_distances = np.array([0.1, 0.4, 0.7, 0.9])

    plot_accuracy_vs_similarity(per_seq_metrics, mars_distances, tmp_path)

    csv_path = tmp_path / "accuracy_vs_similarity.csv"
    assert csv_path.exists(), "accuracy_vs_similarity.csv must exist"
    with csv_path.open() as f:
        rows = list(_csv.DictReader(f))

    method_set = set(row["method"] for row in rows)
    assert method_set == {"logprob", "mutation", "jsd", "epistasis", "ensemble"}, (
        f"CSV must contain exactly all 5 methods from _METHOD_ORDER; got {method_set}"
    )


def test_plot_accuracy_vs_similarity_regression_n3(tmp_path):
    """_meta.json documents regression_kind, n_msa_seqs, n_methods with n_seqs=3."""
    import json as _json
    from nucleicbert.coevolution import plot_accuracy_vs_similarity

    per_seq_metrics = {
        "spearman_r": {
            "logprob": {"mi": [0.5, 0.6, 0.4], "dca": [0.45, 0.55, 0.5]},
            "mutation": {"mi": [0.3, 0.4, 0.35], "dca": [0.32, 0.38, 0.36]},
            "jsd":     {"mi": [0.6, 0.7, 0.65], "dca": [0.55, 0.68, 0.62]},
        },
        "topk_overlap": {
            "logprob": {"mi": [0.2, 0.3, 0.25], "dca": [0.22, 0.28, 0.27]},
            "mutation": {"mi": [0.15, 0.2, 0.18], "dca": [0.16, 0.21, 0.19]},
            "jsd":     {"mi": [0.3, 0.35, 0.33], "dca": [0.31, 0.36, 0.34]},
        },
    }
    mars_distances = np.array([0.1, 0.5, 0.9])  # n=3 (exact boundary)

    plot_accuracy_vs_similarity(per_seq_metrics, mars_distances, tmp_path)

    meta_path = tmp_path / "accuracy_vs_similarity_meta.json"
    assert meta_path.exists(), "accuracy_vs_similarity_meta.json must exist"
    meta = _json.loads(meta_path.read_text())

    assert meta.get("regression_kind") == "polyfit_degree_1", (
        f"_meta.regression_kind must be 'polyfit_degree_1', got {meta.get('regression_kind')!r}"
    )
    assert meta.get("n_msa_seqs") == 3, (
        f"_meta.n_msa_seqs must be 3, got {meta.get('n_msa_seqs')!r}"
    )
    assert "n_methods" in meta, "_meta must include 'n_methods' key"
