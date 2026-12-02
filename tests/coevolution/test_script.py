"""TDD integration tests for scripts/run_pairwise_analysis.py.

The script is loaded via importlib (scripts/ is not a package). main() is
called directly with a monkeypatched sys.argv — no subprocess overhead.
NB_CONFIG is patched to the tiny_bert architecture so the test checkpoint
loads cleanly.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "run_pairwise_analysis.py"

# Tiny-bert architecture override (hidden=32, heads=2, layers=2, vocab=25, max_len=64).
_TINY_CONFIG = {
    "vocab_size": 25,
    "hidden_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "dropout": 0.1,
    "max_length": 64,
    "position_embedding": "learned",
}


def _load_script():
    """Load scripts/run_pairwise_analysis.py as a module (it's not a package)."""
    spec = importlib.util.spec_from_file_location(
        "run_pairwise_analysis", str(_SCRIPT_PATH)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load script from {_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_tiny_checkpoint(tiny_bert, tmp_path) -> Path:
    """Save tiny_bert.state_dict() as a plain-state-dict checkpoint (plain path)."""
    ckpt_path = tmp_path / "tiny.ckpt"
    torch.save(tiny_bert.state_dict(), ckpt_path)
    return ckpt_path


def test_script_importable():
    """script loads as a module and exposes a callable main()."""
    module = _load_script()
    assert hasattr(module, "main")
    assert callable(module.main)


def test_script_jsd_e2e(tiny_bert, synthetic_sequence, synthetic_msa_fasta, tmp_path, monkeypatch):
    """--method jsd produces jsd_apc.npy of shape (L, L) float32."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_pairwise_analysis.py",
        "--method", "jsd",
        "--checkpoint", str(ckpt),
        "--msa", str(synthetic_msa_fasta),
        "--sequence", synthetic_sequence,
        "--output-dir", str(tmp_path),
        "--device", "cpu",
    ])
    module.main()
    out = tmp_path / "jsd_apc.npy"
    assert out.exists(), f"Expected {out} to exist"
    M = np.load(out)
    L = len(synthetic_sequence)
    assert M.shape == (L, L)
    assert M.dtype == np.float32


def test_script_all_methods(tiny_bert, synthetic_sequence, synthetic_msa_fasta, tmp_path, monkeypatch):
    """--method all produces all four MLM outputs + mi_apc.npy + dca.npy."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_pairwise_analysis.py",
        "--method", "all",
        "--checkpoint", str(ckpt),
        "--msa", str(synthetic_msa_fasta),
        "--sequence", synthetic_sequence,
        "--output-dir", str(tmp_path),
        "--device", "cpu",
    ])
    module.main()
    for name in ("logprob_apc.npy", "mutation_apc.npy", "jsd_apc.npy",
                 "epistasis_apc.npy", "mi_apc.npy", "dca.npy"):
        assert (tmp_path / name).exists(), f"Missing output file {name}"


def test_script_json_summary(tiny_bert, synthetic_sequence, synthetic_msa_fasta, tmp_path, monkeypatch):
    """comparison_summary.json exists and has {top_k, results} keys."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_pairwise_analysis.py",
        "--method", "jsd",
        "--checkpoint", str(ckpt),
        "--msa", str(synthetic_msa_fasta),
        "--sequence", synthetic_sequence,
        "--output-dir", str(tmp_path),
        "--device", "cpu",
    ])
    module.main()
    summary_path = tmp_path / "comparison_summary.json"
    assert summary_path.exists()
    with summary_path.open() as f:
        summary = json.load(f)
    assert isinstance(summary, dict)
    assert "top_k" in summary
    assert "results" in summary
    assert isinstance(summary["results"], dict)
    # jsd_apc must be a key in results when --method jsd is used with an MSA
    assert "jsd_apc" in summary["results"]


def test_script_no_msa(tiny_bert, synthetic_sequence, tmp_path, monkeypatch):
    """--method jsd without --msa produces jsd_apc.npy but no MI/DCA outputs."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_pairwise_analysis.py",
        "--method", "jsd",
        "--checkpoint", str(ckpt),
        "--sequence", synthetic_sequence,
        "--output-dir", str(tmp_path),
        "--device", "cpu",
    ])
    module.main()
    assert (tmp_path / "jsd_apc.npy").exists()
    assert not (tmp_path / "mi_apc.npy").exists()
    assert not (tmp_path / "dca.npy").exists()
    summary = json.loads((tmp_path / "comparison_summary.json").read_text())
    # msa_baselines is null (JSON null -> Python None) when --msa is omitted
    assert summary.get("msa_baselines") is None


@pytest.mark.parametrize(("sequence", "expected_top_k"), [
    ("AC", 1),
    ("ACG", 3),
])
def test_script_default_top_k_short_sequences(
    tiny_bert, sequence, expected_top_k, tmp_path, monkeypatch
):
    """Default top_k=None must resolve to a valid pair-count-aware value for short sequences."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_pairwise_analysis.py",
        "--method", "jsd",
        "--checkpoint", str(ckpt),
        "--sequence", sequence,
        "--output-dir", str(tmp_path),
        "--device", "cpu",
    ])

    module.main()

    summary = json.loads((tmp_path / "comparison_summary.json").read_text())
    assert summary["top_k"] == expected_top_k


def test_script_top_k_oversized_raises(tiny_bert, tmp_path, monkeypatch):
    """Explicit top_k above n_pairs must fail loudly in run_pairwise_analysis."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_pairwise_analysis.py",
        "--method", "jsd",
        "--checkpoint", str(ckpt),
        "--sequence", "ACG",
        "--output-dir", str(tmp_path),
        "--top-k", "4",
        "--device", "cpu",
    ])

    with pytest.raises(ValueError, match=r"k must be in \[1, 3\]; got 4"):
        module.main()
