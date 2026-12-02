"""Tests for nucleicbert.coevolution.pipeline.analyze_family.

analyze_family(scorer, msa_path, output_dir, *, contacts_path, top_k,
include_epistasis, verbose) -> dict is the reusable library helper that runs
Stages 1-7 of the per-family analysis (shared with
scripts/run_msa_visualization.py).

The helper must return the same vis_summary dict that run_msa_visualization.py
writes to visualization_summary.json and write 6 PNGs
(logprob.png, mutation.png, jsd.png, spearman_r.png, topk_overlap.png,
summary.png) plus the JSON summary to output_dir.

NB_CONFIG is monkeypatched in each test to the tiny_bert architecture so the
scorer can run on the session-scoped tiny_bert fixture without shape
mismatches.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import PreTrainedTokenizerFast

from nucleicbert.coevolution import CouplingScorer
from nucleicbert.coevolution.pipeline import analyze_family


# Tiny-bert architecture override (hidden=32, heads=2, layers=2, vocab=25,
# max_len=64). MUST match the tiny_bert fixture (tests/conftest.py) and
# mirrors the byte-for-byte _TINY_CONFIG from tests/test_script_msa_visualization.py.
_TINY_CONFIG = {
    "vocab_size": 25,
    "hidden_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "dropout": 0.1,
    "max_length": 64,
    "position_embedding": "learned",
}


@pytest.fixture
def _tokenizer_path() -> Path:
    """Path to the project's HuggingFace tokenizer JSON (shared with conftest)."""
    return (
        Path(__file__).resolve().parent.parent.parent
        / "nucleicbert"
        / "tokenizers"
        / "noncoding_seqs.json"
    )


def _write_contacts_tsv(tmp_path: Path) -> Path:
    """Write a 2-line contacts TSV (0-indexed i j). Mirrors the script-level fixture."""
    p = tmp_path / "contacts.tsv"
    p.write_text("0\t5\n1\t7\n")
    return p


def _scatter_scores(seq_aligned: str, offset: float) -> np.ndarray:
    """Build a deterministic aligned matrix with NaN rows/cols at gap positions."""
    nongap_idx = [i for i, ch in enumerate(seq_aligned) if ch != "-"]
    compact_len = len(nongap_idx)
    compact = np.zeros((compact_len, compact_len), dtype=np.float32)
    for i in range(compact_len):
        for j in range(compact_len):
            compact[i, j] = offset + abs(i - j) + (0.25 if i == j else 0.0)
    full = np.full((len(seq_aligned), len(seq_aligned)), np.nan, dtype=np.float32)
    full[np.ix_(nongap_idx, nongap_idx)] = compact
    return full


@pytest.mark.slow
def test_analyze_family_returns_vis_summary_dict(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path
):
    """Return value: dict keyed by method with spearman_r / topk_overlap stats."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    output_dir = tmp_path / "out"
    vis = analyze_family(scorer, synthetic_msa_fasta, output_dir)

    # Default method set (no --include-epistasis): exactly {logprob, mutation, jsd, ensemble}.
    # Ensemble (mean-rank of the 3 MLM methods) is injected as a 4th method.
    assert set(vis.keys()) == {"logprob", "mutation", "jsd", "ensemble"}

    for method in vis:
        # Per-baseline nesting; no contacts → no precision_at_k.
        assert set(vis[method].keys()) == {"mi", "dca"}
        for baseline in ("mi", "dca"):
            assert set(vis[method][baseline].keys()) == {"spearman_r", "topk_overlap"}
            for metric in ("spearman_r", "topk_overlap"):
                assert set(vis[method][baseline][metric].keys()) == {"mean", "std"}
                assert isinstance(vis[method][baseline][metric]["mean"], float)
                assert isinstance(vis[method][baseline][metric]["std"], float)


@pytest.mark.slow
def test_analyze_family_with_contacts_adds_precision_at_k(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path
):
    """Contacts behavior: every method gains a float precision_at_k key."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    contacts_path = _write_contacts_tsv(tmp_path)
    output_dir = tmp_path / "out"
    vis = analyze_family(
        scorer,
        synthetic_msa_fasta,
        output_dir,
        contacts_path=contacts_path,
    )

    for method in ("logprob", "mutation", "jsd"):
        assert method in vis
        assert "precision_at_k" in vis[method], (
            f"{method} entry missing precision_at_k when contacts_path is supplied"
        )
        assert isinstance(vis[method]["precision_at_k"], float)
        # Top-level keys are the two baselines + precision_at_k
        assert set(vis[method].keys()) == {"mi", "dca", "precision_at_k"}, (
            f"vis[{method!r}] expected {{mi, dca, precision_at_k}}, got {set(vis[method].keys())}"
        )


@pytest.mark.slow
def test_analyze_family_with_epistasis(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path
):
    """include_epistasis=True: returned dict has an additional 'epistasis' key."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    output_dir = tmp_path / "out"
    vis = analyze_family(
        scorer,
        synthetic_msa_fasta,
        output_dir,
        include_epistasis=True,
    )

    assert "epistasis" in vis
    # Epistasis follows the same per-baseline nesting as other methods.
    assert set(vis["epistasis"].keys()) == {"mi", "dca"}
    for baseline in ("mi", "dca"):
        assert set(vis["epistasis"][baseline].keys()) == {"spearman_r", "topk_overlap"}
    # The three defaults also remain.
    assert {"logprob", "mutation", "jsd"}.issubset(vis.keys())


@pytest.mark.slow
def test_analyze_family_writes_output_files(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path
):
    """Disk artifacts: visualization_summary.json + the 6 authoritative PNGs.

    Filename list mirrors tests/test_script_msa_visualization.py EXACTLY:
    logprob.png, mutation.png, jsd.png, spearman_r.png, topk_overlap.png, summary.png.
    No heatmap_/distributions_/summary_ prefixes — visualization.py writes the
    method/metric names verbatim.
    """
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    output_dir = tmp_path / "out"
    analyze_family(scorer, synthetic_msa_fasta, output_dir)

    # Heatmap PNGs — one per MLM method plus ensemble.
    for png_name in ("logprob.png", "mutation.png", "jsd.png", "ensemble.png"):
        assert (output_dir / png_name).exists(), f"Missing heatmap {png_name}"

    # Distribution PNGs — one per metric.
    for png_name in ("spearman_r.png", "topk_overlap.png"):
        assert (output_dir / png_name).exists(), f"Missing distribution {png_name}"

    # Summary PNG.
    assert (output_dir / "summary.png").exists(), "Missing summary.png"

    # visualization_summary.json.
    summary_path = output_dir / "visualization_summary.json"
    assert summary_path.exists(), "Missing visualization_summary.json"
    # Round-trip parse check — the on-disk JSON must be valid and readable.
    parsed = json.loads(summary_path.read_text())
    # Ensemble is the 4th method.
    assert set(parsed.keys()) == {"logprob", "mutation", "jsd", "ensemble"}
    # Each method has the per-baseline nesting on disk.
    for method in ("logprob", "mutation", "jsd", "ensemble"):
        assert set(parsed[method].keys()) == {"mi", "dca"}


@pytest.mark.slow
def test_analyze_family_gapped_msa_produces_finite_comparison_outputs(
    gapped_msa_fasta, tmp_path
):
    """Regression: gapped aligned matrices are compacted before comparison."""
    seqs = ["ACGUACGUAC", "ACG--CGUAC", "-CGUACGU--"]
    per_seq = {
        "logprob": [_scatter_scores(seq, 0.0 + idx) for idx, seq in enumerate(seqs)],
        "mutation": [_scatter_scores(seq, 10.0 + idx) for idx, seq in enumerate(seqs)],
        "jsd": [_scatter_scores(seq, 20.0 + idx) for idx, seq in enumerate(seqs)],
    }

    vis = analyze_family(
        None,
        gapped_msa_fasta,
        tmp_path / "gapped_out",
        score_fn=lambda: per_seq,
    )

    for method in ("logprob", "mutation", "jsd"):
        # Per-baseline nesting — mi and dca buckets under each method.
        for baseline in ("mi", "dca"):
            for metric in ("spearman_r", "topk_overlap"):
                assert np.isfinite(vis[method][baseline][metric]["mean"])
                assert np.isfinite(vis[method][baseline][metric]["std"])


def test_analyze_family_raises_when_compaction_leaves_too_few_pairs(tmp_path):
    """Per-sequence comparisons should fail loudly when a sequence is too gapped to score."""
    msa_path = tmp_path / "too_gapped.fasta"
    msa_path.write_text(">seq0\nACG\n>seq1\nA-G\n>seq2\nAC-\n")
    seqs = ["ACG", "A-G", "AC-"]
    per_seq = {
        "logprob": [_scatter_scores(seq, 0.0 + idx) for idx, seq in enumerate(seqs)],
        "mutation": [_scatter_scores(seq, 10.0 + idx) for idx, seq in enumerate(seqs)],
        "jsd": [_scatter_scores(seq, 20.0 + idx) for idx, seq in enumerate(seqs)],
    }

    with pytest.raises(ValueError, match="logprob sequence 1: compaction left only 1 upper-triangle pair"):
        analyze_family(
            None,
            msa_path,
            tmp_path / "too_gapped_out",
            score_fn=lambda: per_seq,
        )


def test_analyze_family_gapped_sequence_resolves_k_against_compacted_matrix(tmp_path):
    """Explicit top_k must be validated against each compacted ungapped sequence matrix."""
    msa_path = tmp_path / "gapped_for_k.fasta"
    seqs = ["ACGUACGU", "ACG--CGU", "A--UG---"]
    with msa_path.open("w") as f:
        for idx, seq in enumerate(seqs):
            f.write(f">seq{idx}\n{seq}\n")

    per_seq = {
        "logprob": [_scatter_scores(seq, 0.0 + idx) for idx, seq in enumerate(seqs)],
        "mutation": [_scatter_scores(seq, 10.0 + idx) for idx, seq in enumerate(seqs)],
        "jsd": [_scatter_scores(seq, 20.0 + idx) for idx, seq in enumerate(seqs)],
    }

    with pytest.raises(ValueError, match=r"logprob sequence 2: k must be in \[1, 3\]; got 4"):
        analyze_family(
            None,
            msa_path,
            tmp_path / "gapped_k_out",
            top_k=4,
            score_fn=lambda: per_seq,
        )


# =============================================================================
# Per-baseline nested visualization_summary.json
# =============================================================================
# vis[method][baseline][metric] = {mean, std}; baseline in {mi, dca}
# precision_at_k stays top-level-per-method (averaged APC matrix
#   is shared across baselines).

@pytest.mark.slow
def test_analyze_family_writes_per_baseline_schema(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path
):
    """On-disk JSON must be vis[method][baseline][metric] = {mean, std}."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    output_dir = tmp_path / "out"
    analyze_family(scorer, synthetic_msa_fasta, output_dir)

    summary_path = output_dir / "visualization_summary.json"
    assert summary_path.exists()
    vis = json.loads(summary_path.read_text())

    # Top-level shape: the four default methods (3 MLM + ensemble),
    # no precision_at_k (no contacts passed).
    assert set(vis.keys()) == {"logprob", "mutation", "jsd", "ensemble"}, (
        f"expected exactly {{logprob, mutation, jsd, ensemble}}, got {set(vis.keys())}"
    )

    for method in ("logprob", "mutation", "jsd", "ensemble"):
        # Baselines mi and dca appear nested under each method
        assert "mi" in vis[method], (
            f"vis[{method!r}] must contain 'mi' key (per-baseline nesting)"
        )
        assert "dca" in vis[method], (
            f"vis[{method!r}] must contain 'dca' key (per-baseline nesting)"
        )
        # precision_at_k must NOT appear when contacts is absent
        assert "precision_at_k" not in vis[method], (
            f"precision_at_k must be absent without contacts, got {vis[method]!r}"
        )
        for baseline in ("mi", "dca"):
            bucket = vis[method][baseline]
            # Each (method, baseline) holds exactly the two metrics
            assert set(bucket.keys()) == {"spearman_r", "topk_overlap"}, (
                f"vis[{method!r}][{baseline!r}] expected exactly "
                f"{{spearman_r, topk_overlap}}, got {set(bucket.keys())}"
            )
            for metric in ("spearman_r", "topk_overlap"):
                stats = bucket[metric]
                assert set(stats.keys()) == {"mean", "std"}, (
                    f"vis[{method!r}][{baseline!r}][{metric!r}] expected "
                    f"exactly {{mean, std}}, got {set(stats.keys())}"
                )
                # Floats must be Python float (not numpy scalars)
                assert type(stats["mean"]) is float, (
                    f"vis[{method!r}][{baseline!r}][{metric!r}].mean must be "
                    f"Python float, got {type(stats['mean'])}"
                )
                assert type(stats["std"]) is float


@pytest.mark.slow
def test_precision_at_k_remains_top_level_per_method(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path
):
    """precision_at_k stays at vis[method] level (not nested in baselines).

    precision_at_k is computed on the averaged APC'd matrix, not against either
    MI or DCA baseline -- so it must NOT appear inside vis[method]['mi'] or
    vis[method]['dca'].
    """
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    contacts_path = _write_contacts_tsv(tmp_path)
    output_dir = tmp_path / "out"
    analyze_family(
        scorer, synthetic_msa_fasta, output_dir, contacts_path=contacts_path,
    )
    vis = json.loads((output_dir / "visualization_summary.json").read_text())

    for method in ("logprob", "mutation", "jsd"):
        # Top-level precision_at_k present (with contacts)
        assert "precision_at_k" in vis[method], (
            f"vis[{method!r}] must contain top-level precision_at_k with --contacts"
        )
        assert type(vis[method]["precision_at_k"]) is float
        # And NOT nested inside any baseline bucket (averaged matrix is shared)
        assert "precision_at_k" not in vis[method]["mi"], (
            f"precision_at_k must NOT be inside vis[{method!r}]['mi'] -- "
            f"it is computed on the averaged APC matrix, not against MI baseline"
        )
        assert "precision_at_k" not in vis[method]["dca"], (
            f"precision_at_k must NOT be inside vis[{method!r}]['dca'] -- "
            f"it is computed on the averaged APC matrix, not against DCA baseline"
        )


# =============================================================================
# Stage 6.5 orchestrator, pre-APC capture, structured return
# =============================================================================
# Pre-APC averaged matrices must be captured before the second
#   APC pass in pipeline.py Stage 4, so apc_ablation_{method}.csv has distinct
#   pre_apc vs post_apc columns.
# An orchestrator block between Stage 6 (base plots) and
#   Stage 7 (JSON write) invokes the 7 publication plot functions.
# analyze_family has a return_matrices=False default; when True,
#   returns a dataclass AnalyzeFamilyResult(summary, matrices) with a public
#   AnalyzeFamilyMatrices(averaged_apc, mi_matrix, dca_matrix) -- NOT
#   underscore-prefixed keys on a flat dict.

@pytest.mark.slow
def test_pre_apc_captured_before_stage6_apc(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path
):
    """apc_ablation_jsd.csv has distinct pre_apc vs post_apc columns on non-trivial input."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    contacts_tsv = tmp_path / "contacts.tsv"
    contacts_tsv.write_text("0\t5\n1\t7\n")
    output_dir = tmp_path / "out"
    analyze_family(scorer, synthetic_msa_fasta, output_dir, contacts_path=contacts_tsv)

    csv_path = output_dir / "apc_ablation_jsd.csv"
    assert csv_path.exists(), (
        "Stage 6.5 must emit apc_ablation_jsd.csv"
    )
    import csv as _csv
    with csv_path.open() as f:
        reader = _csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    assert fieldnames is not None
    assert "pre_apc" in fieldnames, (
        f"apc_ablation_jsd.csv must have pre_apc column; fields={fieldnames}"
    )
    assert "post_apc" in fieldnames, (
        f"apc_ablation_jsd.csv must have post_apc column; fields={fieldnames}"
    )
    differs = any(row["pre_apc"] != row["post_apc"] for row in rows)
    assert differs, (
        "expected at least one cell where pre_apc != post_apc "
        "(proves pre-APC matrix was captured before Stage 6's second APC)"
    )


@pytest.mark.slow
def test_analyze_family_returns_structured_result_when_return_matrices(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path
):
    """analyze_family(..., return_matrices=True) returns AnalyzeFamilyResult.

    AnalyzeFamilyResult dataclass exposes public .summary and .matrices fields
    (NOT underscore-prefixed keys on a dict). AnalyzeFamilyMatrices exposes
    public averaged_apc / mi_matrix / dca_matrix attributes.
    """
    import importlib
    pipeline = importlib.import_module("nucleicbert.coevolution.pipeline")
    assert hasattr(pipeline, "analyze_family"), "analyze_family missing"
    assert hasattr(pipeline, "AnalyzeFamilyResult"), (
        "AnalyzeFamilyResult dataclass missing (replaces "
        "underscore-prefixed keys in the returned dict)"
    )
    assert hasattr(pipeline, "AnalyzeFamilyMatrices"), (
        "AnalyzeFamilyMatrices dataclass missing"
    )

    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    result = pipeline.analyze_family(
        scorer, synthetic_msa_fasta, tmp_path / "out",
        contacts_path=None, top_k=None, return_matrices=True,
    )
    # Structural assertions.
    assert isinstance(result, pipeline.AnalyzeFamilyResult), (
        f"return_matrices=True must return AnalyzeFamilyResult; got {type(result).__name__}"
    )
    assert isinstance(result.summary, dict), (
        f"result.summary must be a dict; got {type(result.summary).__name__}"
    )
    assert result.matrices is not None, (
        "result.matrices must be populated when return_matrices=True"
    )
    assert isinstance(result.matrices, pipeline.AnalyzeFamilyMatrices), (
        f"result.matrices must be AnalyzeFamilyMatrices; got {type(result.matrices).__name__}"
    )
    assert hasattr(result.matrices, "averaged_apc"), (
        "AnalyzeFamilyMatrices must have public 'averaged_apc' field"
    )
    assert hasattr(result.matrices, "mi_matrix"), (
        "AnalyzeFamilyMatrices must have public 'mi_matrix' field"
    )
    assert hasattr(result.matrices, "dca_matrix"), (
        "AnalyzeFamilyMatrices must have public 'dca_matrix' field"
    )
    # NEGATIVE assertions: underscore-prefixed keys on the summary
    # dict must NOT appear.
    assert "_averaged_apc" not in result.summary, (
        "summary dict must NOT contain '_averaged_apc' key"
    )
    assert "_mi_matrix" not in result.summary, (
        "summary dict must NOT contain '_mi_matrix' key"
    )
    assert "_dca_matrix" not in result.summary, (
        "summary dict must NOT contain '_dca_matrix' key"
    )


@pytest.mark.slow
def test_analyze_family_default_return_is_bare_summary_dict(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path
):
    """return_matrices=False (default) returns the bare summary dict.

    Backward-compatibility contract: callers that don't opt into
    return_matrices=True receive the bare summary dict. analyze_family must
    ACCEPT the explicit return_matrices=False kwarg and the result must
    remain a bare dict.
    """
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    # Explicit return_matrices=False exercises the kwarg surface.
    result = analyze_family(
        scorer, synthetic_msa_fasta, tmp_path / "out", return_matrices=False,
    )
    assert isinstance(result, dict), (
        f"default (return_matrices=False) must return bare dict; got {type(result).__name__}"
    )
    # And specifically NOT the AnalyzeFamilyResult dataclass.
    import importlib
    pipeline = importlib.import_module("nucleicbert.coevolution.pipeline")
    if hasattr(pipeline, "AnalyzeFamilyResult"):
        assert not isinstance(result, pipeline.AnalyzeFamilyResult), (
            "default return must stay a bare dict, not AnalyzeFamilyResult"
        )


# =============================================================================
# Ensemble end-to-end + Stage 6.6 attention block.
# =============================================================================


@pytest.mark.slow
def test_analyze_family_emits_ensemble(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path,
):
    """vis_summary["ensemble"][baseline][metric] = {mean, std}."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    output_dir = tmp_path / "out"
    analyze_family(scorer, synthetic_msa_fasta, output_dir, contacts_path=None)

    vis = json.loads((output_dir / "visualization_summary.json").read_text())
    assert "ensemble" in vis, (
        f"'ensemble' must appear as a top-level method key in vis_summary; "
        f"got {sorted(vis.keys())}"
    )
    assert set(vis["ensemble"].keys()) == {"mi", "dca"}, (
        f"vis['ensemble'] keys must be {{mi, dca}} when no contacts; "
        f"got {set(vis['ensemble'].keys())}"
    )
    for baseline in ("mi", "dca"):
        assert set(vis["ensemble"][baseline].keys()) == {"spearman_r", "topk_overlap"}
        for metric in ("spearman_r", "topk_overlap"):
            stats = vis["ensemble"][baseline][metric]
            assert set(stats.keys()) == {"mean", "std"}
            assert isinstance(stats["mean"], float)
            assert isinstance(stats["std"], float)
    # No contacts -> no precision_at_k.
    assert "precision_at_k" not in vis["ensemble"], (
        "precision_at_k must NOT appear without contacts"
    )


@pytest.mark.slow
def test_analyze_family_ensemble_with_contacts(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path,
):
    """ensemble.precision_at_k with contacts; ensemble.png written."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")
    contacts_tsv = _write_contacts_tsv(tmp_path)

    output_dir = tmp_path / "out"
    analyze_family(
        scorer, synthetic_msa_fasta, output_dir,
        contacts_path=contacts_tsv, top_k=5,
    )

    vis = json.loads((output_dir / "visualization_summary.json").read_text())
    assert "ensemble" in vis
    assert "precision_at_k" in vis["ensemble"], (
        "precision_at_k must appear under vis['ensemble'] when contacts provided"
    )
    p_at_k = vis["ensemble"]["precision_at_k"]
    assert isinstance(p_at_k, float) and 0.0 <= p_at_k <= 1.0, (
        f"precision_at_k must be float in [0, 1]; got {p_at_k!r}"
    )
    # ensemble.png must land alongside the other heatmaps.
    assert (output_dir / "ensemble.png").is_file(), (
        "ensemble.png must be written by plot_heatmaps when ensemble is in averaged_apc"
    )


@pytest.mark.slow
def test_ensemble_is_mean_rank_of_three(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path,
):
    """Ensemble = mean-rank of 3 post-APC methods.

    Bypasses MLM scoring via `score_fn=...` and consumes the structured return
    via `return_matrices=True` (locked contract — no .npz cache reads).
    """
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    # Build a deterministic, gap-free 3-seq fasta of length L=12 — small but non-trivial.
    # Sequences must have positional variation across rows so MI/DCA baselines do
    # NOT produce constant upper-triangle ranks (which would crash Spearman before
    # the ensemble assertion runs).
    L = 12
    fasta = tmp_path / "ens.fasta"
    fasta.write_text(
        ">seq0\nACGUACGUACGU\n"
        ">seq1\nGUACGUACGUAC\n"
        ">seq2\nUCAGUCAGUCAG\n"
    )

    # Build deterministic per-seq matrices for 3 methods. Same matrix per seq
    # so averaging is a no-op; we then assert the averaged-APC ensemble equals
    # the mean-rank of the 3 averaged-APC methods.
    rng = np.random.default_rng(2026)
    M_lp = rng.standard_normal((L, L)).astype(np.float32)
    M_lp = (M_lp + M_lp.T) / 2.0
    np.fill_diagonal(M_lp, 0.0)
    M_mu = rng.standard_normal((L, L)).astype(np.float32)
    M_mu = (M_mu + M_mu.T) / 2.0
    np.fill_diagonal(M_mu, 0.0)
    M_js = rng.standard_normal((L, L)).astype(np.float32)
    M_js = (M_js + M_js.T) / 2.0
    np.fill_diagonal(M_js, 0.0)

    def _score_fn():
        return {
            "logprob": [M_lp.copy(), M_lp.copy(), M_lp.copy()],
            "mutation": [M_mu.copy(), M_mu.copy(), M_mu.copy()],
            "jsd":     [M_js.copy(), M_js.copy(), M_js.copy()],
        }

    result = analyze_family(
        scorer, fasta, tmp_path / "out",
        contacts_path=None, top_k=None,
        score_fn=_score_fn, return_matrices=True,
    )
    # Contract — return_matrices=True must yield AnalyzeFamilyResult.
    assert hasattr(result, "matrices") and result.matrices is not None, (
        "return_matrices=True must populate AnalyzeFamilyResult.matrices"
    )
    assert "ensemble" in result.matrices.averaged_apc, (
        f"averaged_apc must include 'ensemble'; got "
        f"{sorted(result.matrices.averaged_apc.keys())}"
    )

    # Independently compute the expected mean-rank ensemble from post-APC inputs.
    # Project uses _average_rank for tie-aware Spearman semantics.
    from nucleicbert.coevolution.apc import apply_apc
    from nucleicbert.coevolution.comparison import _average_rank

    M_lp_apc = apply_apc(M_lp).astype(np.float32)
    M_mu_apc = apply_apc(M_mu).astype(np.float32)
    M_js_apc = apply_apc(M_js).astype(np.float32)
    iu = np.triu_indices(L, k=1)
    r_lp = _average_rank(M_lp_apc[iu])
    r_mu = _average_rank(M_mu_apc[iu])
    r_js = _average_rank(M_js_apc[iu])
    expected_ranks = (r_lp + r_mu + r_js) / 3.0  # upper-tri vector

    # Read the pipeline-produced ensemble matrix (averaged_apc -> post-APC ensemble).
    ens = result.matrices.averaged_apc["ensemble"]
    assert ens.shape == (L, L), f"ensemble matrix shape mismatch: {ens.shape}"
    # The averaged_apc ensemble is APC'd; its upper-tri values reflect the
    # post-APC mean-rank scaffold. We verify the SHAPE of the ranking — each
    # method-by-method position is consistent.
    # We don't assert byte equality because pipeline applies APC after building
    # the ensemble. Instead, we assert that `result.matrices.averaged_apc`
    # carries an ensemble entry whose RANKS on the upper-tri are monotonic with
    # `expected_ranks`. Practical check:
    actual_ranks = _average_rank(ens[iu])
    # Spearman correlation of two rank vectors == Pearson correlation -> 1.0
    # iff ranks are monotonic-equivalent. Stage 4 of the pipeline applies APC
    # a SECOND time to the per-seq mean-rank ensemble matrix (Stage 4 uniform
    # `apply_apc` over averaged_apc.items()), so byte-equality is impossible
    # — APC is non-monotonic on the rank scaffold and perturbs ranks slightly.
    # rho ~ 0.95-0.99 across seeds for L=12; the contract is "strong rank
    # correlation", not byte equality.
    a = (actual_ranks - actual_ranks.mean())
    b = (expected_ranks - expected_ranks.mean())
    denom = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    assert denom > 0.0, "rank vectors must have non-zero variance"
    rho = float((a * b).sum() / denom)
    assert rho > 0.95, (
        f"ensemble matrix ranks must be strongly correlated "
        f"with the mean-rank of the 3 post-APC methods; got rho={rho:.4f}"
    )


@pytest.mark.slow
def test_analyze_family_attention_analysis_writes_artifacts(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path,
):
    """Stage 6.6 attention block writes 4 artifacts."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    output_dir = tmp_path / "out"
    analyze_family(
        scorer, synthetic_msa_fasta, output_dir,
        contacts_path=None,
        attention_analysis=True,
        attention_sample_size=4,
    )

    assert (output_dir / "attention_per_layer.png").is_file(), (
        "attention_per_layer.png must be written by Stage 6.6"
    )
    assert (output_dir / "attention_per_layer.csv").is_file(), (
        "attention_per_layer.csv must be written by Stage 6.6"
    )
    assert (output_dir / "attention_per_layer_meta.json").is_file(), (
        "attention_per_layer_meta.json must be written by Stage 6.6"
    )
    assert (output_dir / "attention_couplings.npz").is_file(), (
        "attention_couplings.npz must be written by Stage 6.6"
    )
    # No atomic-write orphans.
    assert list(output_dir.glob("*.tmp.*")) == [], (
        f"no .tmp.* orphans permitted; got {list(output_dir.glob('*.tmp.*'))}"
    )


@pytest.mark.slow
def test_analyze_family_default_path_no_attention(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path,
):
    """Invariant: default attention_analysis=False -> ZERO attention artifacts/calls."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    # Spy on compute_attention_couplings — must NOT be invoked on default path.
    def _fail_spy(*a, **kw):
        pytest.fail(
            "compute_attention_couplings called on default path "
            f"(args={a!r}, kwargs={kw!r})"
        )
    monkeypatch.setattr(
        "nucleicbert.coevolution.attention.compute_attention_couplings",
        _fail_spy,
        raising=False,
    )

    output_dir = tmp_path / "out"
    analyze_family(scorer, synthetic_msa_fasta, output_dir)

    assert not (output_dir / "attention_per_layer.png").exists(), (
        "attention_per_layer.png must NOT exist on default path"
    )
    assert not (output_dir / "attention_couplings.npz").exists(), (
        "attention_couplings.npz must NOT exist on default path"
    )


# =============================================================================
# MARS training-similarity: analyze_family mars_index_path kwarg (Stage 6.7)
# =============================================================================

@pytest.mark.slow
def test_analyze_family_writes_training_similarity_csv(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path,
):
    """analyze_family(mars_index_path=PATH) writes training_similarity.csv."""
    import csv as _csv
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    # Build a tiny MARS index inline
    from nucleicbert.coevolution.mars_index import build_index as _bi, save as _sv
    mars_sequences = [
        "ACGUACGUACGUACGUACGU",
        "GGGGAAAACCCCUUUUACGU",
        "UUUUACGUACGUACGUACGU",
    ]
    mars_corpus = tmp_path / "mars_corpus"
    mars_corpus.mkdir()
    (mars_corpus / "seqs.txt").write_text("\n".join(mars_sequences) + "\n")
    mars_idx = _bi(mars_corpus, k=15)
    mars_npz = tmp_path / "mars_index.npz"
    _sv(mars_idx, mars_npz)

    output_dir = tmp_path / "out"
    analyze_family(
        scorer,
        synthetic_msa_fasta,
        output_dir,
        contacts_path=None,
        mars_index_path=mars_npz,
    )

    csv_path = output_dir / "training_similarity.csv"
    assert csv_path.exists(), "training_similarity.csv must be written when mars_index_path provided"

    with csv_path.open() as f:
        reader = _csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    assert fieldnames == ["sequence_idx", "distance_to_nearest_mars_seq"], (
        f"training_similarity.csv must have fieldnames "
        f"['sequence_idx', 'distance_to_nearest_mars_seq'], got {fieldnames}"
    )
    # synthetic_msa_fasta has 10 sequences
    assert len(rows) == 10, (
        f"Expected 10 rows (one per MSA sequence), got {len(rows)}"
    )
    for row in rows:
        dist = float(row["distance_to_nearest_mars_seq"])
        assert 0.0 <= dist <= 1.0, (
            f"distance_to_nearest_mars_seq must be in [0.0, 1.0], got {dist}"
        )


@pytest.mark.slow
def test_analyze_family_default_mars_kwargs_bit_identical(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, _tokenizer_path,
):
    """analyze_family with explicit MARS defaults is bit-identical to no-MARS call.

    Locks the invariant: mars_index_path=None with explicit defaults must not change
    any existing output artifacts vs a call without MARS kwargs.
    """
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer_a = CouplingScorer(tiny_bert, tokenizer, device="cpu")
    scorer_b = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    # Call without MARS kwargs
    analyze_family(scorer_a, synthetic_msa_fasta, out_a)

    # Explicit defaults
    analyze_family(
        scorer_b,
        synthetic_msa_fasta,
        out_b,
        mars_index_path=None,
        mars_index=None,
        novel_threshold=0.3,
        violin_color_mars=False,
    )

    # training_similarity.csv must NOT appear when mars_index_path=None
    assert not (out_a / "training_similarity.csv").exists(), (
        "training_similarity.csv must NOT exist when mars_index_path=None"
    )
    assert not (out_b / "training_similarity.csv").exists(), (
        "training_similarity.csv must NOT exist when explicit mars_index_path=None"
    )

    # visualization_summary.json must be byte-identical
    bytes_a = (out_a / "visualization_summary.json").read_bytes()
    bytes_b = (out_b / "visualization_summary.json").read_bytes()
    assert bytes_a == bytes_b, (
        "visualization_summary.json must be byte-identical when explicit MARS defaults "
        "match the call without MARS arguments"
    )


@pytest.mark.slow
def test_analyze_family_short_seq_logs_stderr(
    tiny_bert, tmp_path, monkeypatch, _tokenizer_path, capsys,
):
    """Short MSA sequences (< k=15) get distance=1.0 and a stderr log."""
    import nucleicbert.models.bert as _bert_mod
    import re
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_tokenizer_path))
    scorer = CouplingScorer(tiny_bert, tokenizer, device="cpu")

    # Build MARS index with normal-length sequences
    from nucleicbert.coevolution.mars_index import build_index as _bi, save as _sv
    mars_corpus = tmp_path / "mars_corpus"
    mars_corpus.mkdir()
    (mars_corpus / "seqs.txt").write_text(
        "ACGUACGUACGUACGUACGU\nGGGGAAAACCCCUUUUACGU\n"
    )
    mars_idx = _bi(mars_corpus, k=15)
    mars_npz = tmp_path / "mars_index.npz"
    _sv(mars_idx, mars_npz)

    # Construct MSA with one short row (< 15 residues post-degap).
    # All rows must be same alignment length; use gaps to achieve short degap.
    # seq0: "ACGUACGUACGUACGUACGU" + 10 gaps = 30 cols, 20 residues post-degap
    # seq1: "ACGU" + 26 gaps = 30 cols, 4 residues post-degap (< k=15)
    short_msa = tmp_path / "short_msa.fa"
    short_msa.write_text(
        ">seq0\nACGUACGUACGUACGUACGU----------\n"
        ">seq1\nACGU--------------------------\n"
        ">seq2\nUUUUACGUACGUACGUACGU----------\n"
    )

    output_dir = tmp_path / "out"
    analyze_family(
        scorer,
        short_msa,
        output_dir,
        contacts_path=None,
        mars_index_path=mars_npz,
    )

    # Check stderr for the short-seq log
    captured = capsys.readouterr()
    stderr_text = captured.err
    assert re.search(r"sequence_idx=\d+: degapped length \d+ < k=15", stderr_text), (
        f"stderr must contain pattern 'sequence_idx=N: degapped length M < k=15'; "
        f"got: {stderr_text!r}"
    )

    # The short-seq row must have distance=1.0
    import csv as _csv
    csv_path = output_dir / "training_similarity.csv"
    assert csv_path.exists(), "training_similarity.csv must exist"
    with csv_path.open() as f:
        rows = list(_csv.DictReader(f))
    short_rows = [r for r in rows if float(r["distance_to_nearest_mars_seq"]) == 1.0]
    assert len(short_rows) >= 1, (
        "At least one row with distance=1.0 expected (the short seq)"
    )
