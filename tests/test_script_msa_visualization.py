"""Integration tests for scripts/run_msa_visualization.py.

The script is loaded via importlib (scripts/ is not a package). main() is
called directly with a monkeypatched sys.argv — no subprocess overhead.
NB_CONFIG is patched to the tiny_bert architecture so the test checkpoint
loads cleanly. Mirrors the test pattern from tests/coevolution/test_script.py.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


# This file lives directly under tests/ — only two .parent hops to reach repo root
# (unlike tests/coevolution/test_script.py which uses three).
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "run_msa_visualization.py"

# Tiny-bert architecture override (hidden=32, heads=2, layers=2, vocab=25, max_len=64).
# MUST match the architecture of the session-scoped tiny_bert fixture so its
# state_dict loads without key/shape mismatch.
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
    """Load scripts/run_msa_visualization.py as a module (it's not a package)."""
    spec = importlib.util.spec_from_file_location(
        "run_msa_visualization", str(_SCRIPT_PATH)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load script from {_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_tiny_checkpoint(tiny_bert, tmp_path) -> Path:
    """Save tiny_bert.state_dict() as a plain-state-dict checkpoint (plain state-dict path)."""
    ckpt_path = tmp_path / "tiny.ckpt"
    torch.save(tiny_bert.state_dict(), ckpt_path)
    return ckpt_path


def _write_contacts_tsv(tmp_path: Path) -> Path:
    """Write a minimal two-column TSV of contact pairs (0-indexed i j).

    Pairs (0, 5) and (1, 7) both satisfy 0 <= i < j < 30 so they fit inside
    the synthetic_msa_fasta 30-column alignment.
    """
    p = tmp_path / "contacts.tsv"
    p.write_text("0\t5\n1\t7\n")
    return p


def test_script_importable():
    """Script loads as a module and exposes a callable main()."""
    module = _load_script()
    assert hasattr(module, "main"), "scripts/run_msa_visualization.py must expose main()"
    assert callable(module.main), "main must be callable"


def test_script_e2e(tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch):
    """Running the script produces the 6 PNGs + visualization_summary.json."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--methods", "logprob", "mutation", "jsd",
        "--device", "cpu",
    ])
    module.main()

    # Heatmap PNGs — one per MLM method
    for png_name in ("logprob.png", "mutation.png", "jsd.png"):
        assert (output_dir / png_name).exists(), f"Missing heatmap {png_name}"

    # Distribution PNGs — one per metric
    for png_name in ("spearman_r.png", "topk_overlap.png"):
        assert (output_dir / png_name).exists(), f"Missing distribution {png_name}"

    # Summary PNG
    assert (output_dir / "summary.png").exists(), "Missing summary.png"

    # visualization_summary.json
    assert (output_dir / "visualization_summary.json").exists(), \
        "Missing visualization_summary.json"


def test_script_contacts(tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch):
    """--contacts adds precision_at_k to every method entry in the JSON summary."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    contacts_path = _write_contacts_tsv(tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--contacts", str(contacts_path),
        "--output-dir", str(output_dir),
        "--methods", "logprob", "mutation", "jsd",
        "--device", "cpu",
    ])
    module.main()

    summary_path = output_dir / "visualization_summary.json"
    assert summary_path.exists(), "Missing visualization_summary.json"
    summary = json.loads(summary_path.read_text())

    # Every method entry gains precision_at_k when contacts provided
    for method in ("logprob", "mutation", "jsd"):
        assert method in summary, f"Missing method {method!r} in JSON summary"
        assert "precision_at_k" in summary[method], (
            f"Expected precision_at_k in {method} entry when --contacts is passed"
        )
        assert isinstance(summary[method]["precision_at_k"], float), (
            f"precision_at_k must be float, got {type(summary[method]['precision_at_k'])}"
        )
        # Per-baseline mi/dca buckets present alongside precision_at_k.
        assert set(summary[method].keys()) == {"mi", "dca", "precision_at_k"}, (
            f"vis[{method!r}] expected {{mi, dca, precision_at_k}}, "
            f"got {set(summary[method].keys())}"
        )


def test_script_epistasis(tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch):
    """--include-epistasis adds epistasis to heatmaps and JSON summary."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--include-epistasis",
        "--device", "cpu",
    ])
    module.main()

    # Epistasis heatmap PNG must appear alongside the other three
    assert (output_dir / "epistasis.png").exists(), \
        "Missing epistasis.png when --include-epistasis is passed"

    # Epistasis must appear as a method key in the JSON summary
    summary = json.loads((output_dir / "visualization_summary.json").read_text())
    assert "epistasis" in summary, "Missing 'epistasis' key in JSON summary"
    # Epistasis has per-baseline nesting like other methods.
    assert set(summary["epistasis"].keys()) == {"mi", "dca"}, (
        f"vis['epistasis'] expected {{mi, dca}}, got {set(summary['epistasis'].keys())}"
    )
    for baseline in ("mi", "dca"):
        assert "spearman_r" in summary["epistasis"][baseline]
        assert "topk_overlap" in summary["epistasis"][baseline]


def test_json_summary_structure(tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch):
    """JSON summary has mean/std of spearman_r and topk_overlap per method (no precision_at_k when contacts absent)."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--methods", "logprob", "mutation", "jsd",
        "--device", "cpu",
    ])
    module.main()

    summary = json.loads((output_dir / "visualization_summary.json").read_text())

    # The four default methods when --include-epistasis is NOT passed:
    # the 3 MLM methods plus ensemble (mean-rank ensemble).
    assert set(summary.keys()) == {"logprob", "mutation", "jsd", "ensemble"}, (
        f"Expected methods {{logprob, mutation, jsd, ensemble}}, got {set(summary.keys())}"
    )

    for method, entry in summary.items():
        # Per-baseline nesting; no precision_at_k without contacts.
        assert "precision_at_k" not in entry, (
            f"{method} entry must NOT contain precision_at_k when --contacts is absent"
        )
        assert set(entry.keys()) == {"mi", "dca"}, (
            f"{method} entry must have exactly {{mi, dca}} keys, got {list(entry.keys())}"
        )
        for baseline in ("mi", "dca"):
            bucket = entry[baseline]
            assert set(bucket.keys()) == {"spearman_r", "topk_overlap"}, (
                f"{method}.{baseline} must have exactly [spearman_r, topk_overlap], "
                f"got {list(bucket.keys())}"
            )
            for metric in ("spearman_r", "topk_overlap"):
                stats = bucket[metric]
                assert set(stats.keys()) == {"mean", "std"}, (
                    f"{method}.{baseline}.{metric} must have exactly [mean, std], "
                    f"got {list(stats.keys())}"
                )
                assert isinstance(stats["mean"], float), (
                    f"{method}.{baseline}.{metric}.mean must be float, got {type(stats['mean'])}"
                )
                assert isinstance(stats["std"], float), (
                    f"{method}.{baseline}.{metric}.std must be float, got {type(stats['std'])}"
                )


# -----------------------------------------------------------------------------
# --num-gpus on run_msa_visualization.py
# -----------------------------------------------------------------------------

def test_num_gpus_flag(tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch):
    """--num-gpus 0 mirrors run_pipeline.py; CPU path runs end-to-end.

    Parses the new flag and delegates to the CPU code path (0 GPUs == CPU).
    Confirms the visualization pipeline still produces visualization_summary.json.
    """
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--num-gpus", "0",  # flag must be accepted
    ])
    module.main()  # must not raise SystemExit on argparse

    assert (output_dir / "visualization_summary.json").exists(), \
        "--num-gpus 0 must drive the CPU analysis path end-to-end"


@pytest.mark.parametrize("bad_pair", [
    ["--num-gpus", "2", "--device", "cpu"],
    ["--num-gpus", "1", "--device", "cuda:0"],
])
def test_num_gpus_device_mutex(tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, capsys, bad_pair):
    """--num-gpus + EXPLICIT --device rejected.

    Sentinel-based mutex (as in run_pipeline.py) — fires on EXPLICIT --device use
    even when the user passes the default value "cpu".
    """
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        *bad_pair,
    ])
    with pytest.raises(SystemExit) as ei:
        module.main()
    assert ei.value.code != 0, f"expected non-zero exit, got {ei.value.code!r}"
    err = capsys.readouterr().err
    assert "mutually exclusive" in err, (
        f"stderr must name mutex error for {bad_pair!r}; got: {err!r}"
    )
    assert "--num-gpus" in err and "--device" in err, (
        f"mutex error must name both flags; got: {err!r}"
    )


# -----------------------------------------------------------------------------
# Baseline cache flags + single-family scope
# -----------------------------------------------------------------------------

def test_vis_baseline_cache_flag_accepted(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """--baseline-cache DIR parses on run_msa_visualization.py."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--baseline-cache", str(cache_dir),
    ])
    module.main()  # must not raise on argparse


def test_vis_no_cache_flag_accepted(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """--no-cache parses on run_msa_visualization.py."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--no-cache",
    ])
    module.main()


def test_vis_force_recompute_flag_accepted(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """--force-recompute parses on run_msa_visualization.py."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--force-recompute",
    ])
    module.main()


def test_vis_no_cache_force_recompute_mutex(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, capsys,
):
    """--no-cache + --force-recompute is a parser.error."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--no-cache", "--force-recompute",
    ])
    with pytest.raises(SystemExit) as ei:
        module.main()
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "--no-cache" in err
    assert "--force-recompute" in err


def test_vis_size_gt1_crashes(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """run_msa_visualization is single-family only.

    Running it under ``mpiexec -n 2`` makes no sense (single MSA, no dispatch
    dimension). The script must raise RuntimeError naming BOTH "single-family
    scope" and the observed size so users don't silently double-execute.
    """
    # Patch BOTH the sys.modules _mpi AND the package attribute.
    # Some earlier tests (test_no_mpi4py_import_on_default_path) delitem the
    # _mpi module from sys.modules and reload it — monkeypatch restores the
    # sys.modules entry but leaves a stale package attribute. The script's
    # `from nucleicbert.coevolution._mpi import get_size` resolves via the
    # package attribute, so we patch that too to make this test suite-order-
    # robust. Also reload the sys.modules one so any direct attribute access
    # from existing imports sees the patched get_size.
    import nucleicbert.coevolution as _coev_pkg
    _mpi_sysmod = sys.modules["nucleicbert.coevolution._mpi"]
    _mpi_pkgattr = _coev_pkg._mpi
    monkeypatch.setattr(_mpi_sysmod, "get_size", lambda: 2)
    monkeypatch.setattr(_mpi_pkgattr, "get_size", lambda: 2)
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
    ])
    with pytest.raises(RuntimeError, match=r"single-family scope.*size=2"):
        module.main()


def test_vis_baseline_cache_is_dir(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """--baseline-cache is a DIR, file lives at DIR/baselines.npz.

    Symmetric with ``scripts/run_pipeline.py`` where the default cache path
    is ``{output_dir}/{accession}/baselines.npz``. Users pass a directory;
    the filename is owned by the cache layer, not the CLI.
    """
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--baseline-cache", str(cache_dir),   # a DIRECTORY
        "--device", "cpu",
    ])
    module.main()
    assert (cache_dir / "baselines.npz").exists(), (
        "--baseline-cache DIR should place the cache file at DIR/baselines.npz"
    )


# =============================================================================
# Null-control / plot CLI flags on scripts/run_msa_visualization.py
# =============================================================================
# Flags: --shuffle-columns, --null-seed, --calibration-bins,
#   --apc-ablation-method.
# --shuffle-columns orchestrates a dual pass.
# Shuffled artifacts go to the sibling {output_dir}_null/ directory.
# Empty contacts files are rejected at the CLI boundary.

def test_shuffle_columns_flag_accepted(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """--shuffle-columns parses on run_msa_visualization.py."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    contacts_path = _write_contacts_tsv(tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--contacts", str(contacts_path),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--shuffle-columns",
    ])
    module.main()  # must not raise on argparse


def test_null_seed_requires_shuffle_columns(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, capsys,
):
    """--null-seed without --shuffle-columns is a parser.error.

    The error is a structured parser.error naming the conditional, NOT the
    incidental "unrecognized arguments" message argparse prints when a flag
    is entirely unknown. We assert the specific required-with structure
    (an undefined flag would give 'unrecognized arguments' instead).
    """
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--null-seed", "7",   # no --shuffle-columns
    ])
    with pytest.raises(SystemExit) as ei:
        module.main()
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "--null-seed" in err, f"stderr must name --null-seed; got {err!r}"
    # Lock the structured error (not the incidental 'unrecognized arguments'
    # path argparse uses before --null-seed is even defined).
    assert "unrecognized" not in err.lower(), (
        "--null-seed must be a DEFINED flag with a conditional parser.error, "
        "not an unrecognized-argument incidental error. "
        f"stderr={err!r}"
    )
    assert "--shuffle-columns" in err, (
        "the parser.error must name the required conditional flag "
        f"--shuffle-columns; got {err!r}"
    )


def test_shuffle_columns_null_sibling(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """--shuffle-columns writes sibling {output_dir}_null/ with full artifact mirror."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    contacts_path = _write_contacts_tsv(tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--contacts", str(contacts_path),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--shuffle-columns",
    ])
    module.main()
    null_dir = output_dir.parent / (output_dir.name + "_null")
    assert null_dir.exists(), f"sibling null dir {null_dir} missing"
    for name in ("triptych_jsd.png", "pr_roc.png", "visualization_summary.json"):
        assert (null_dir / name).exists(), (
            f"null-pass artifact {name} missing under {null_dir}"
        )


def test_shuffle_columns_cache_isolation(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """Shuffled pass has a distinct baselines.npz from the real pass."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    contacts_path = _write_contacts_tsv(tmp_path)
    output_dir = tmp_path / "out"
    real_cache = tmp_path / "cache"
    real_cache.mkdir()
    null_cache = tmp_path / "cache_null"
    null_cache.mkdir()
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--contacts", str(contacts_path),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--shuffle-columns",
        "--baseline-cache", str(real_cache),
    ])
    module.main()
    real_npz = real_cache / "baselines.npz"
    null_npz = (tmp_path / "cache_null") / "baselines.npz"
    # The real pass must have written its cache. The shuffled pass writes a
    # sibling cache (implementation detail: either auto-sibling or derived from
    # the output path). We assert that at least TWO distinct baselines.npz
    # files exist on disk and their bytes differ (shuffled FASTA has a
    # different SHA-256 key, so baselines are NOT reused).
    all_npz = sorted(tmp_path.rglob("baselines.npz"))
    assert len(all_npz) >= 2, (
        f"shuffled pass should yield a distinct baselines cache; found {all_npz}"
    )
    bytes_set = {p.read_bytes() for p in all_npz}
    assert len(bytes_set) >= 2, (
        "shuffled and real baselines.npz must differ in bytes"
    )


def test_shuffle_columns_pr_roc_null_overlay(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """The real-pass pr_roc meta has null_traces populated from the shuffled pass."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    contacts_path = _write_contacts_tsv(tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--contacts", str(contacts_path),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--shuffle-columns",
    ])
    module.main()
    real_meta = json.loads((output_dir / "pr_roc_meta.json").read_text())
    assert real_meta.get("null_traces"), (
        "real-pass pr_roc_meta.json null_traces must be non-empty under --shuffle-columns"
    )
    null_dir = output_dir.parent / (output_dir.name + "_null")
    null_meta = json.loads((null_dir / "pr_roc_meta.json").read_text())
    assert not null_meta.get("null_traces"), (
        "null-pass pr_roc_meta.json null_traces must be empty/absent"
    )


def test_calibration_bins_lt_2_rejected(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, capsys,
):
    """--calibration-bins < 2 is a parser.error."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--calibration-bins", "1",
    ])
    with pytest.raises(SystemExit) as ei:
        module.main()
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "--calibration-bins" in err, f"stderr must name --calibration-bins; got {err!r}"
    assert ">= 2" in err, f"stderr must say '>= 2'; got {err!r}"


@pytest.mark.parametrize("method_flag", ["logprob", "mutation", "jsd", "all"])
def test_apc_ablation_method_choices_accepted(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, method_flag,
):
    """--apc-ablation-method accepts {logprob, mutation, jsd, all}."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--methods", "logprob", "mutation", "jsd",
        "--device", "cpu",
        "--apc-ablation-method", method_flag,
    ])
    module.main()
    if method_flag == "all":
        # 'all' emits one PNG per BERT method.
        for method in ("logprob", "mutation", "jsd"):
            assert (output_dir / f"apc_ablation_{method}.png").exists(), (
                f"apc_ablation_{method}.png missing"
            )
    else:
        # Explicit method name emits only that single PNG.
        assert (output_dir / f"apc_ablation_{method_flag}.png").exists(), (
            f"apc_ablation_{method_flag}.png missing"
        )


def test_default_methods_are_logprob_and_jsd(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """Without --methods only logprob and jsd are computed (no ensemble)."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
    ])
    module.main()
    summary = json.loads((output_dir / "visualization_summary.json").read_text())
    assert set(summary.keys()) == {"logprob", "jsd"}, (
        f"default methods must be {{logprob, jsd}}, got {set(summary.keys())}"
    )
    assert not (output_dir / "mutation.png").exists()


def test_apc_ablation_method_must_be_computed(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, capsys,
):
    """--apc-ablation-method naming a method absent from --methods is a parser error."""
    module = _load_script()
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", "FAKE",
        "--output-dir", str(tmp_path / "out"),
        "--apc-ablation-method", "mutation",
    ])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--apc-ablation-method mutation requires that method in --methods" in err, err


def test_shuffle_columns_without_contacts_rejected(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, capsys,
):
    """--shuffle-columns requires --contacts (PR/ROC null overlay needs positives).

    Must be a structured parser.error, NOT the incidental 'unrecognized
    arguments' error argparse emits before --shuffle-columns is defined.
    """
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--shuffle-columns",  # no --contacts
    ])
    with pytest.raises(SystemExit) as ei:
        module.main()
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "--shuffle-columns" in err, f"stderr must name --shuffle-columns; got {err!r}"
    assert "--contacts" in err, f"stderr must name --contacts; got {err!r}"
    # Lock the structured error shape.
    assert "unrecognized" not in err.lower(), (
        "--shuffle-columns must be a DEFINED flag with a conditional "
        f"parser.error, not an unrecognized-argument error. stderr={err!r}"
    )


def test_shuffle_columns_rejects_empty_contacts_file(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, capsys,
):
    """--shuffle-columns + empty contacts file raises parser.error at CLI boundary."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    empty_tsv = tmp_path / "empty.tsv"
    empty_tsv.write_bytes(b"")   # zero-byte contacts file
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--contacts", str(empty_tsv),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--shuffle-columns",
    ])
    with pytest.raises(SystemExit) as ei:
        module.main()
    assert ei.value.code != 0
    err = capsys.readouterr().err
    assert "--shuffle-columns requires a non-empty contacts file" in err, (
        f"exact substring missing from stderr; got {err!r}"
    )
    assert str(empty_tsv) in err, (
        f"error message must mention the empty-file path; got {err!r}"
    )


def test_shuffle_columns_rejects_header_only_contacts_file(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, capsys,
):
    """--shuffle-columns + header-only contacts file (no data rows) raises parser.error."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    header_only = tmp_path / "header_only.tsv"
    header_only.write_text("# only a comment line\n\n# another comment\n")
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--contacts", str(header_only),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--shuffle-columns",
    ])
    with pytest.raises(SystemExit) as ei:
        module.main()
    assert ei.value.code != 0
    err = capsys.readouterr().err
    assert "--shuffle-columns requires a non-empty contacts file" in err, (
        f"exact substring missing from stderr; got {err!r}"
    )


# =============================================================================
# --attention-analysis / --attention-sample-size CLI surface
# (sentinel mutex, single-script and dual-pass behaviour).
# =============================================================================


def test_attention_sample_size_requires_attention_analysis(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch, capsys,
):
    """--attention-sample-size without --attention-analysis -> parser.error."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--attention-sample-size", "16",
    ])
    with pytest.raises(SystemExit) as ei:
        module.main()
    assert ei.value.code == 2, f"argparse error must exit 2; got {ei.value.code}"
    err = capsys.readouterr().err
    assert "--attention-sample-size requires --attention-analysis" in err, (
        f"stderr must contain the exact mutex error message; got {err!r}"
    )


def test_attention_analysis_default_sample_size(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """--attention-analysis without --attention-sample-size -> default 32 forwarded."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"

    forwarded: dict = {}

    def _spy(scorer, msa_path, output_dir_arg, **kwargs):
        forwarded["attention_analysis"] = kwargs.get("attention_analysis")
        forwarded["attention_sample_size"] = kwargs.get("attention_sample_size")
        # Return a minimal dict so the script's main() can complete.
        return {}

    monkeypatch.setattr(
        "nucleicbert.coevolution.pipeline.analyze_family", _spy,
    )
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--attention-analysis",
    ])
    module.main()
    assert forwarded.get("attention_analysis") is True, (
        f"--attention-analysis must forward attention_analysis=True; "
        f"got {forwarded!r}"
    )
    assert forwarded.get("attention_sample_size") == 32, (
        f"default --attention-sample-size must be 32; got {forwarded!r}"
    )


def test_attention_analysis_produces_all_artifacts(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """End-to-end: --attention-analysis writes all 4 attention artifacts."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    contacts_path = _write_contacts_tsv(tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--contacts", str(contacts_path),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--attention-analysis",
        "--attention-sample-size", "4",
    ])
    module.main()
    assert (output_dir / "attention_per_layer.png").is_file(), (
        "attention_per_layer.png must be written end-to-end"
    )
    assert (output_dir / "attention_per_layer.csv").is_file(), (
        "attention_per_layer.csv must be written end-to-end"
    )
    assert (output_dir / "attention_per_layer_meta.json").is_file(), (
        "attention_per_layer_meta.json must be written end-to-end"
    )
    assert (output_dir / "attention_couplings.npz").is_file(), (
        "attention_couplings.npz must be written end-to-end"
    )
    # Legacy artifacts still land.
    assert (output_dir / "visualization_summary.json").is_file()


def test_default_path_no_attention_forward(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """Default path (no --attention-analysis) -> ZERO calls to compute_attention_couplings."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    output_dir = tmp_path / "out"

    def _fail_spy(*a, **kw):
        pytest.fail(
            "compute_attention_couplings called on default path"
        )

    monkeypatch.setattr(
        "nucleicbert.coevolution.attention.compute_attention_couplings",
        _fail_spy,
        raising=False,
    )
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(output_dir),
        "--device", "cpu",
    ])
    module.main()
    assert not (output_dir / "attention_per_layer.png").exists(), (
        "attention_per_layer.png must NOT exist on default path"
    )
    assert not (output_dir / "attention_couplings.npz").exists(), (
        "attention_couplings.npz must NOT exist on default path"
    )


def test_dual_pass_no_attention_on_null(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """--shuffle-columns null pass MUST NOT emit attention artifacts."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    contacts_path = _write_contacts_tsv(tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--contacts", str(contacts_path),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--shuffle-columns",
        "--null-seed", "42",
        "--attention-analysis",
        "--attention-sample-size", "4",
    ])
    module.main()
    # REAL output dir gets all 4 attention artifacts.
    assert (output_dir / "attention_per_layer.png").is_file(), (
        "Real-pass dir must contain attention_per_layer.png"
    )
    assert (output_dir / "attention_couplings.npz").is_file(), (
        "Real-pass dir must contain attention_couplings.npz"
    )
    # NULL sibling dir must NOT contain attention artifacts.
    null_dir = output_dir.parent / (output_dir.name + "_null")
    assert not (null_dir / "attention_per_layer.png").exists(), (
        f"null pass must NOT emit attention_per_layer.png in {null_dir}"
    )
    assert not (null_dir / "attention_couplings.npz").exists(), (
        f"null pass must NOT emit attention_couplings.npz in {null_dir}"
    )
    assert not (null_dir / "attention_per_layer.csv").exists()
    assert not (null_dir / "attention_per_layer_meta.json").exists()


# =============================================================================
# MARS cross-cutting CLI mutex tests
# =============================================================================

def test_violin_color_mars_requires_mars_index(tmp_path):
    """Cross-cutting: --violin-color-mars without --mars-index is a sentinel mutex error.

    Must be the sentinel mutex error, not argparse's 'unrecognized arguments'.
    """
    import subprocess
    result = subprocess.run(
        [
            sys.executable, str(_REPO_ROOT / "scripts" / "run_msa_visualization.py"),
            "--msa", "FAKE.fa",
            "--checkpoint", "FAKE",
            "--violin-color-mars",
        ],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode != 0, (
        "--violin-color-mars without --mars-index must exit non-zero"
    )
    assert b"--violin-color-mars requires --mars-index" in result.stderr, (
        f"stderr must contain '--violin-color-mars requires --mars-index'; "
        f"got: {result.stderr.decode()!r}"
    )


def test_violin_color_mars_re_renders(tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch):
    """--violin-color-mars with --mars-index produces different PNGs than no-flag run."""
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    control_dir = tmp_path / "control"
    mars_dir = tmp_path / "mars"

    # Build a tiny MARS index
    from nucleicbert.coevolution.mars_index import build_index as _bi, save as _sv
    mars_corpus = tmp_path / "mars_corpus"
    mars_corpus.mkdir()
    (mars_corpus / "seqs.txt").write_text(
        "ACGUACGUACGUACGUACGU\nGGGGAAAACCCCUUUUACGU\nUUUUACGUACGUACGUACGU\n"
    )
    mars_idx = _bi(mars_corpus, k=15)
    mars_npz = tmp_path / "mars_index.npz"
    _sv(mars_idx, mars_npz)

    # Control run: no MARS flags
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(control_dir),
        "--device", "cpu",
    ])
    module.main()

    # MARS run: with --mars-index and --violin-color-mars
    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--output-dir", str(mars_dir),
        "--device", "cpu",
        "--mars-index", str(mars_npz),
        "--violin-color-mars",
    ])
    module.main()

    # Both dirs must have the distribution PNGs (same filenames, no _mars suffix)
    assert (mars_dir / "spearman_r.png").exists(), "mars_dir must have spearman_r.png"
    assert (mars_dir / "topk_overlap.png").exists(), "mars_dir must have topk_overlap.png"

    # Pixel content must differ: viridis colour overlay changes the PNG bytes
    assert (mars_dir / "spearman_r.png").read_bytes() != (control_dir / "spearman_r.png").read_bytes(), (
        "--violin-color-mars must change spearman_r.png pixel content"
    )
    assert (mars_dir / "topk_overlap.png").read_bytes() != (control_dir / "topk_overlap.png").read_bytes(), (
        "--violin-color-mars must change topk_overlap.png pixel content"
    )


def test_dual_pass_null_pass_no_mars_artifacts(
    tiny_bert, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """Cross-cutting: dual-pass null pass must NOT emit MARS artifacts (training_similarity.csv).

    Locks the dual-pass null-side discipline:
    the real pass emits training_similarity.csv, the null pass MUST NOT.
    """
    module = _load_script()
    monkeypatch.setattr(module, "NB_CONFIG", _TINY_CONFIG)
    ckpt = _make_tiny_checkpoint(tiny_bert, tmp_path)
    contacts_path = _write_contacts_tsv(tmp_path)
    output_dir = tmp_path / "out"

    # Build a tiny MARS index
    from nucleicbert.coevolution.mars_index import build_index as _bi, save as _sv
    mars_corpus = tmp_path / "mars_corpus"
    mars_corpus.mkdir()
    (mars_corpus / "seqs.txt").write_text(
        "ACGUACGUACGUACGUACGU\nGGGGAAAACCCCUUUUACGU\nUUUUACGUACGUACGUACGU\n"
    )
    mars_idx = _bi(mars_corpus, k=15)
    mars_npz = tmp_path / "mars_index.npz"
    _sv(mars_idx, mars_npz)

    monkeypatch.setattr(sys, "argv", [
        "run_msa_visualization.py",
        "--msa", str(synthetic_msa_fasta),
        "--checkpoint", str(ckpt),
        "--contacts", str(contacts_path),
        "--output-dir", str(output_dir),
        "--device", "cpu",
        "--shuffle-columns",
        "--null-seed", "0",
        "--mars-index", str(mars_npz),
    ])
    module.main()

    null_dir = output_dir.parent / (output_dir.name + "_null")

    # Real pass MUST emit training_similarity.csv
    assert (output_dir / "training_similarity.csv").exists(), (
        "Real pass must emit training_similarity.csv when --mars-index provided"
    )
    # Null pass MUST NOT emit training_similarity.csv
    assert not (null_dir / "training_similarity.csv").exists(), (
        "null pass must NOT emit training_similarity.csv "
        f"(null dir: {null_dir})"
    )
