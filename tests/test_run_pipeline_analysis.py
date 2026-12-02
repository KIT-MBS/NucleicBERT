"""Tests for scripts/run_pipeline.py::_run_analysis_phase.

Scope:
- Stage 0 model load (weights_only=False)
- Stage 2 per-family analyze_family call with auto-wired contacts_path
- --skip-download existence guards (crash loudly)
- Login-node torch isolation (no top-level torch import in the script)

The script is loaded via importlib.util (scripts/ is not a package). main() is
invoked directly via a monkeypatched sys.argv. analyze_family is monkey-patched
on nucleicbert.coevolution.pipeline module scope so the function-local
`from nucleicbert.coevolution.pipeline import analyze_family` inside
_run_analysis_phase resolves to the spy (Python's function-local imports read
from sys.modules after the first module load, and importlib.import_module goes
through module __dict__, so replacing `_pipeline_mod.analyze_family` before
_run_analysis_phase runs is sufficient).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest


_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "run_pipeline.py"


# Tiny-bert architecture override matching tests/conftest.py::tiny_bert and
# tests/test_script_msa_visualization.py::_TINY_CONFIG exactly.
_TINY_CONFIG = {
    "vocab_size": 25,
    "hidden_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "dropout": 0.1,
    "max_length": 64,
    "position_embedding": "learned",
}


def _load_run_pipeline():
    """Load scripts/run_pipeline.py as a module (scripts/ is not a package)."""
    # Clear any cached copy so each test gets a fresh module where function-local
    # imports re-resolve through the (possibly-monkeypatched) sys.modules entries.
    sys.modules.pop("run_pipeline", None)
    spec = importlib.util.spec_from_file_location("run_pipeline", str(_SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load script from {_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_pipeline"] = module
    spec.loader.exec_module(module)
    return module


def _make_tiny_checkpoint(tiny_bert, tmp_path: Path) -> Path:
    """Save tiny_bert.state_dict() with Lightning-style 'model.' prefix keys.

    Stage 0 in _run_analysis_phase does
        state_dict = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    so we emulate Lightning's wrapping here.
    """
    import torch
    ckpt_path = tmp_path / "tiny.ckpt"
    wrapped = {"state_dict": {f"model.{k}": v for k, v in tiny_bert.state_dict().items()}}
    torch.save(wrapped, ckpt_path)
    return ckpt_path


def _make_tiny_plain_state_dict_checkpoint(tiny_bert, tmp_path: Path) -> Path:
    """Save tiny_bert.state_dict() as a plain state-dict checkpoint."""
    import torch

    ckpt_path = tmp_path / "tiny_plain.ckpt"
    torch.save(tiny_bert.state_dict(), ckpt_path)
    return ckpt_path


def _make_family_dir(
    tmp_path: Path,
    accession: str,
    synthetic_msa_fasta: Path | None,
    *,
    write_filtered: bool,
    write_metadata: bool,
    contacts_bytes: bytes | None,
) -> Path:
    """Construct a per-family directory matching the pipeline's layout for --skip-download."""
    fam = tmp_path / "out" / accession
    fam.mkdir(parents=True)
    if write_filtered:
        assert synthetic_msa_fasta is not None
        (fam / "alignment.filtered.fasta").write_bytes(
            Path(synthetic_msa_fasta).read_bytes()
        )
    if write_metadata:
        (fam / "metadata.json").write_text(json.dumps({
            "n_seqs_raw": 10,
            "n_seqs_filtered": 10,
            "msa_length": 30,
            "gap_cols_removed": 0,
            "m_eff": 5.0,
            "filters": {
                "min_seqs": 1,
                "max_gap_frac": 1.0,
                "max_sequences": 500,
            },
        }))
    if contacts_bytes is not None:
        (fam / "contacts.tsv").write_bytes(contacts_bytes)
    return fam


def _patch_tier_manifest(monkeypatch, accession: str = "RF00005") -> None:
    """Make load_tier_manifest return a single synthetic entry regardless of tier."""
    import nucleicbert.coevolution.download as _dl_mod

    def _fake_manifest(tier):
        return [{
            "accession": accession,
            "description": "tRNA",
            "msa_type": "seed",
            "citation": "synthetic",
            "expected_n_seqs": 10,
            "filters": {
                "min_seqs": 1,
                "max_gap_frac": 1.0,
                "max_sequences": 500,
            },
        }]

    monkeypatch.setattr(_dl_mod, "load_tier_manifest", _fake_manifest)


def _patch_nb_config(monkeypatch) -> None:
    """Force nucleicbert.models.bert.NB_CONFIG to tiny architecture for tests."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)


def _make_spy():
    """Return (spy, calls) where spy mimics analyze_family and records its call list.

    Real ``analyze_family`` writes ``{output_dir}/visualization_summary.json``
    and the rank-0 aggregate at the tail of
    ``_run_analysis_phase`` reads it via ``build_aggregate_summary``. The spy
    must therefore emit a minimal valid summary file; without it the aggregate
    crashes loudly before the test can assert anything.

    Schema kept tight: one method (``logprob``) × both baselines (``mi``,
    ``dca``) × both metrics (``spearman_r``, ``topk_overlap``). No
    ``precision_at_k`` so build_precision_summary contributes zero rows
    cleanly and plot_precision_heatmap short-circuits.
    """
    calls = []

    def _spy(
        scorer,
        msa_path,
        output_dir,
        *,
        contacts_path=None,
        top_k=None,
        include_epistasis=False,
        verbose=False,
        score_fn=None,
        baselines_cache=None,
        shuffle_seed=None,      # tier-level --shuffle-columns forward
        **_extra_kwargs,         # forward-compat sink for future kwargs
    ):
        calls.append({
            "scorer": scorer,
            "msa_path": Path(msa_path),
            "output_dir": Path(output_dir),
            "contacts_path": None if contacts_path is None else Path(contacts_path),
            "top_k": top_k,
            "include_epistasis": include_epistasis,
            "verbose": verbose,
            "score_fn": score_fn,
            "baselines_cache": (
                None if baselines_cache is None else Path(baselines_cache)
            ),
            "shuffle_seed": shuffle_seed,
        })
        # Mirror the real Stage-7 write so build_aggregate_summary on rank 0
        # has something to walk. Per-method/per-baseline/per-metric mean+std
        # is the minimum schema accepted by aggregate._read_family_summary.
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        vis_summary = {
            "logprob": {
                "mi": {
                    "spearman_r":   {"mean": 0.0, "std": 0.0},
                    "topk_overlap": {"mean": 0.0, "std": 0.0},
                },
                "dca": {
                    "spearman_r":   {"mean": 0.0, "std": 0.0},
                    "topk_overlap": {"mean": 0.0, "std": 0.0},
                },
            },
        }
        (out / "visualization_summary.json").write_text(json.dumps(vis_summary))
        return vis_summary

    return _spy, calls


def _install_spy(monkeypatch):
    """Replace analyze_family on the pipeline module BEFORE run_pipeline imports it."""
    import nucleicbert.coevolution.pipeline as _pipeline_mod
    spy, calls = _make_spy()
    monkeypatch.setattr(_pipeline_mod, "analyze_family", spy)
    return calls


def _base_argv(ckpt: Path, out_dir: Path) -> list[str]:
    return [
        "run_pipeline.py",
        "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--skip-download",
        "--device", "cpu",
    ]


# -----------------------------------------------------------------------------
# Test 1: --skip-download missing alignment.filtered.fasta -> FileNotFoundError
# -----------------------------------------------------------------------------
def test_skip_download_missing_filtered_fasta_raises(
    tiny_bert, tmp_path, monkeypatch
):
    _patch_nb_config(monkeypatch)
    _patch_tier_manifest(monkeypatch)

    # metadata.json present, alignment.filtered.fasta intentionally absent.
    _make_family_dir(
        tmp_path, "RF00005", synthetic_msa_fasta=None,
        write_filtered=False, write_metadata=True, contacts_bytes=None,
    )

    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    monkeypatch.setattr(sys, "argv", _base_argv(ckpt, tmp_path / "out"))

    mod = _load_run_pipeline()
    with pytest.raises(FileNotFoundError) as excinfo:
        mod.main()

    msg = str(excinfo.value)
    assert "RF00005" in msg, f"error must name the family, got: {msg!r}"
    assert "alignment.filtered.fasta" in msg, (
        f"error must name the missing path, got: {msg!r}"
    )


# -----------------------------------------------------------------------------
# Test 2: --skip-download missing metadata.json -> FileNotFoundError
# -----------------------------------------------------------------------------
def test_skip_download_missing_metadata_raises(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch
):
    _patch_nb_config(monkeypatch)
    _patch_tier_manifest(monkeypatch)

    # alignment.filtered.fasta present, metadata.json intentionally absent.
    _make_family_dir(
        tmp_path, "RF00005", synthetic_msa_fasta,
        write_filtered=True, write_metadata=False, contacts_bytes=None,
    )

    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    monkeypatch.setattr(sys, "argv", _base_argv(ckpt, tmp_path / "out"))

    mod = _load_run_pipeline()
    with pytest.raises(FileNotFoundError) as excinfo:
        mod.main()

    msg = str(excinfo.value)
    assert "RF00005" in msg, f"error must name the family, got: {msg!r}"
    assert "metadata.json" in msg, f"error must name the missing path, got: {msg!r}"


# -----------------------------------------------------------------------------
# Test 3: non-empty contacts.tsv -> analyze_family called with contacts_path set
# -----------------------------------------------------------------------------
def test_analyze_family_called_with_contacts_path_when_tsv_nonempty(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch
):
    _patch_nb_config(monkeypatch)
    _patch_tier_manifest(monkeypatch)

    fam = _make_family_dir(
        tmp_path, "RF00005", synthetic_msa_fasta,
        write_filtered=True, write_metadata=True,
        contacts_bytes=b"0\t5\n1\t7\n",
    )

    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    calls = _install_spy(monkeypatch)

    monkeypatch.setattr(sys, "argv", _base_argv(ckpt, tmp_path / "out"))

    mod = _load_run_pipeline()
    mod.main()

    assert len(calls) == 1, f"analyze_family should be called once, got {len(calls)}"
    assert calls[0]["contacts_path"] == (fam / "contacts.tsv"), (
        f"contacts_path must be the concrete file path when tsv is non-empty; "
        f"got {calls[0]['contacts_path']!r}"
    )
    assert calls[0]["msa_path"] == (fam / "alignment.filtered.fasta")
    assert calls[0]["output_dir"] == fam


# -----------------------------------------------------------------------------
# Test 4: zero-byte contacts.tsv -> analyze_family called with contacts_path=None
# -----------------------------------------------------------------------------
def test_analyze_family_called_with_contacts_path_none_when_tsv_zero_bytes(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch
):
    _patch_nb_config(monkeypatch)
    _patch_tier_manifest(monkeypatch)

    fam = _make_family_dir(
        tmp_path, "RF00005", synthetic_msa_fasta,
        write_filtered=True, write_metadata=True, contacts_bytes=b"",
    )
    # Sanity-check zero-byte invariant.
    assert (fam / "contacts.tsv").stat().st_size == 0

    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    calls = _install_spy(monkeypatch)

    monkeypatch.setattr(sys, "argv", _base_argv(ckpt, tmp_path / "out"))

    mod = _load_run_pipeline()
    mod.main()

    assert len(calls) == 1
    assert calls[0]["contacts_path"] is None, (
        f"contacts_path must be None when tsv is zero-byte; "
        f"got {calls[0]['contacts_path']!r}"
    )


# -----------------------------------------------------------------------------
# Test 5: absent contacts.tsv -> analyze_family called with contacts_path=None
# -----------------------------------------------------------------------------
def test_analyze_family_called_with_contacts_path_none_when_tsv_absent(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch
):
    _patch_nb_config(monkeypatch)
    _patch_tier_manifest(monkeypatch)

    fam = _make_family_dir(
        tmp_path, "RF00005", synthetic_msa_fasta,
        write_filtered=True, write_metadata=True, contacts_bytes=None,
    )
    assert not (fam / "contacts.tsv").exists()

    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    calls = _install_spy(monkeypatch)

    monkeypatch.setattr(sys, "argv", _base_argv(ckpt, tmp_path / "out"))

    mod = _load_run_pipeline()
    mod.main()

    assert len(calls) == 1
    assert calls[0]["contacts_path"] is None, (
        f"contacts_path must be None when tsv is absent; "
        f"got {calls[0]['contacts_path']!r}"
    )


# -----------------------------------------------------------------------------
# Test 6: plain state-dict checkpoints work in run_pipeline Stage 0 too
# -----------------------------------------------------------------------------
def test_plain_state_dict_checkpoint_supported(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch
):
    _patch_nb_config(monkeypatch)
    _patch_tier_manifest(monkeypatch)

    fam = _make_family_dir(
        tmp_path, "RF00005", synthetic_msa_fasta,
        write_filtered=True, write_metadata=True, contacts_bytes=None,
    )

    ckpt = _make_tiny_plain_state_dict_checkpoint(tiny_bert, tmp_path)
    calls = _install_spy(monkeypatch)
    monkeypatch.setattr(sys, "argv", _base_argv(ckpt, tmp_path / "out"))

    mod = _load_run_pipeline()
    mod.main()

    assert len(calls) == 1, f"analyze_family should be called once, got {len(calls)}"
    assert calls[0]["msa_path"] == (fam / "alignment.filtered.fasta")
    assert calls[0]["output_dir"] == fam


# -----------------------------------------------------------------------------
# Test 7: regression guard — no top-level torch import in scripts/run_pipeline.py
# -----------------------------------------------------------------------------
def test_top_level_torch_import_absent():
    """Static guard: function-local imports are indented, so top-level
    'import torch' / 'from torch ...' lines start at column 0."""
    src = _SCRIPT_PATH.read_text()
    offending = [
        ln for ln in src.splitlines()
        if ln.startswith("import torch") or ln.startswith("from torch ")
    ]
    assert offending == [], (
        f"torch leaked to module scope in scripts/run_pipeline.py: {offending}"
    )
