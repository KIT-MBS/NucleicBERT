"""Integration tests for scripts/run_pipeline.py.

Scope: argparse surface + mutex validation + Stage 1 download-phase
wiring + --dry-run listing + atomic contacts.tsv writer. The analysis phase
(Stage 0 + Stage 2) is covered in tests/test_run_pipeline_analysis.py.

Tests here use subprocess (not importlib) because the key invariant — "no top-
level torch import" — is only observable from a fresh process.
--dry-run and the mutex checks are all torch-free by construction.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "run_pipeline.py"
_PYTHON = sys.executable


def _run(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Invoke scripts/run_pipeline.py in a subprocess with a clean env."""
    return subprocess.run(
        [_PYTHON, str(_SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd is not None else str(_REPO_ROOT),
        check=False,
    )


def test_script_file_exists_and_executable():
    """scripts/run_pipeline.py must exist and have the executable bit set."""
    assert _SCRIPT_PATH.exists(), f"{_SCRIPT_PATH} missing"
    mode = _SCRIPT_PATH.stat().st_mode
    assert mode & 0o111, "run_pipeline.py must be executable"


def test_agg_backend_set_before_pyplot_reachable_import():
    """matplotlib.use('Agg') must appear BEFORE numpy import."""
    text = _SCRIPT_PATH.read_text().splitlines()
    agg_line = next(
        (i for i, ln in enumerate(text) if 'matplotlib.use("Agg")' in ln),
        None,
    )
    numpy_line = next(
        (i for i, ln in enumerate(text) if ln.strip().startswith("import numpy")),
        None,
    )
    assert agg_line is not None, 'matplotlib.use("Agg") must appear in the file'
    assert numpy_line is not None, "import numpy must appear in the file"
    assert agg_line < numpy_line, (
        "matplotlib.use('Agg') must be set BEFORE any import that can reach pyplot "
        "(including numpy, which is imported below our Agg guard)."
    )


def test_no_top_level_torch_import():
    """scripts/run_pipeline.py must not import torch at module level.

    _run_analysis_phase uses function-local torch imports
    (indented, not module-level). The static distinction between top-level and
    function-local imports is column 0 — Python syntax requires top-level
    statements to start at column 0.
    """
    text = _SCRIPT_PATH.read_text()
    for line in text.splitlines():
        # Column-0 check only — function-local imports are indented.
        assert not line.startswith("import torch"), (
            f"Unexpected top-level torch import: {line!r}"
        )
        assert not line.startswith("from torch"), (
            f"Unexpected top-level torch import: {line!r}"
        )


def test_no_eager_coevolution_package_import():
    """Only submodule imports — bypass nucleicbert/coevolution/__init__.py."""
    text = _SCRIPT_PATH.read_text()
    assert "from nucleicbert.coevolution import" not in text, (
        "run_pipeline.py must import from submodules (e.g. "
        "nucleicbert.coevolution.download), NOT from the package root "
        "(which eagerly imports scorer/torch)."
    )
    assert "from nucleicbert.coevolution.download import" in text
    assert "from nucleicbert.coevolution.prepare import" in text


def test_argparse_surface_has_all_14_flags():
    """The 14 required flags must all be wired up."""
    text = _SCRIPT_PATH.read_text()
    required = [
        "--tier",
        "--accession",
        "--checkpoint",
        "--output-dir",
        "--download-only",
        "--skip-download",
        "--dry-run",
        "--min-seqs",
        "--max-gap-frac",
        "--max-sequences",
        "--top-k",
        "--device",
        "--include-epistasis",
        "--verbose",
    ]
    for flag in required:
        assert flag in text, f"Missing required argparse flag: {flag}"


def test_dry_run_prints_header_and_row_and_exits_zero():
    """--dry-run emits tabular listing on stdout and exits 0."""
    r = _run("--tier", "small", "--dry-run")
    assert r.returncode == 0, f"Non-zero exit: stdout={r.stdout!r} stderr={r.stderr!r}"
    lines = r.stdout.strip().splitlines()
    assert len(lines) >= 2, f"Expected >=2 lines, got {lines!r}"
    assert lines[0].startswith("accession"), f"Header row missing, got {lines[0]!r}"
    assert lines[1].startswith("RF00005"), f"First family row missing, got {lines[1]!r}"


def test_dry_run_does_not_have_top_level_torch_import():
    """The SCRIPT's source has no top-level torch import.

    The package-level __init__.py still eagerly
    imports scorer (torch), so importing the package root transitively pulls
    torch into sys.modules. The contract enforced here is that
    run_pipeline.py's source text contains no top-level torch import.

    _run_analysis_phase uses function-local torch imports
    (indented). The column-0 check below is the correct static distinction.
    """
    text = _SCRIPT_PATH.read_text()
    for line in text.splitlines():
        assert not line.startswith("import torch"), (
            f"Unexpected top-level torch import: {line!r}"
        )
        assert not line.startswith("from torch"), (
            f"Unexpected top-level torch import: {line!r}"
        )


def test_mutex_download_only_plus_skip_download():
    """--download-only + --skip-download is rejected."""
    r = _run("--tier", "small", "--download-only", "--skip-download")
    assert r.returncode != 0
    assert "mutually exclusive" in r.stderr


def test_mutex_download_only_plus_dry_run():
    """--download-only + --dry-run is rejected."""
    r = _run("--tier", "small", "--download-only", "--dry-run")
    assert r.returncode != 0
    assert "mutually exclusive" in r.stderr


def test_mutex_skip_download_plus_dry_run():
    """--skip-download + --dry-run is rejected."""
    r = _run("--tier", "small", "--skip-download", "--dry-run", "--checkpoint", "fake.ckpt")
    assert r.returncode != 0
    assert "mutually exclusive" in r.stderr


def test_checkpoint_required_unless_download_only_or_dry_run():
    """--checkpoint is required when neither --download-only nor --dry-run is set."""
    r = _run("--tier", "small")
    assert r.returncode != 0
    assert "--checkpoint is required" in r.stderr


def test_tier_or_accession_required():
    """At least one of --tier or --accession must be supplied."""
    r = _run()
    assert r.returncode != 0
    assert "one of --tier or --accession is required" in r.stderr


def test_accession_without_tier_uses_argparse_error():
    """--accession without --tier is argparse-style (exit 2, usage+error lines)."""
    r = _run("--accession", "RF00005")
    assert r.returncode != 0
    assert r.returncode == 2, f"Expected argparse exit 2, got {r.returncode}"
    assert "usage:" in r.stderr
    assert "error:" in r.stderr
    assert "--accession without --tier" in r.stderr


def test_analysis_phase_wired():
    """_run_analysis_phase is fully implemented.

    Stage 0 + Stage 2 wiring is present: function-local analyze_family import
    from nucleicbert.coevolution.pipeline, CouplingScorer construction, and the
    shared checkpoint loader call are all resolved to real code paths
    (no NotImplementedError stub).
    """
    text = _SCRIPT_PATH.read_text()
    # Stub must be gone.
    assert "raise NotImplementedError" not in text, (
        "NotImplementedError stub must be replaced with real Stage 0 + Stage 2 wiring"
    )
    # Function still defined.
    assert "def _run_analysis_phase(" in text
    # Function-local imports of the torch-requiring helpers landed.
    assert "from nucleicbert.coevolution.pipeline import analyze_family" in text
    assert "from nucleicbert.coevolution.scorer import CouplingScorer" in text
    assert "load_state_dict_from_checkpoint" in text


def test_helper_names_wired():
    """Structural check: both helpers defined AND invoked."""
    text = _SCRIPT_PATH.read_text()
    # _write_contacts_tsv: definition + one or more call sites.
    assert text.count("_write_contacts_tsv") >= 2
    # _resolve_filter_kwargs: definition + one or more call sites.
    assert text.count("_resolve_filter_kwargs") >= 2


def test_write_contacts_tsv_non_empty(tmp_path):
    """_write_contacts_tsv produces two-column 0-indexed TSV, byte-compat with _parse_contacts."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("rp", str(_SCRIPT_PATH))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    pairs = [(0, 5), (1, 7), (2, 8)]
    target = tmp_path / "contacts.tsv"
    module._write_contacts_tsv(pairs, target, "RF00005", verbose=False)

    assert target.exists()
    text = target.read_text()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert len(lines) == 3
    assert lines[0] == "0\t5"
    assert lines[1] == "1\t7"
    assert lines[2] == "2\t8"

    # Byte-compat with nucleicbert.coevolution.pipeline._parse_contacts.
    from nucleicbert.coevolution.pipeline import _parse_contacts
    arr = _parse_contacts(str(target))
    assert arr.shape == (3, 2)
    assert arr.tolist() == [[0, 5], [1, 7], [2, 8]]


def test_write_contacts_tsv_empty_pairs_writes_zero_byte(tmp_path, capsys):
    """Empty pairs -> zero-byte file, stderr log."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("rp", str(_SCRIPT_PATH))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    target = tmp_path / "contacts.tsv"
    module._write_contacts_tsv([], target, "RFXXXXX", verbose=False)

    assert target.exists()
    assert target.stat().st_size == 0
    captured = capsys.readouterr()
    assert "RFXXXXX" in captured.err
    assert "zero-byte" in captured.err


def test_resolve_filter_kwargs_cli_overrides_manifest():
    """CLI --min-seqs / --max-gap-frac / --max-sequences override manifest values when set."""
    import argparse
    import importlib.util

    spec = importlib.util.spec_from_file_location("rp", str(_SCRIPT_PATH))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    entry = {
        "accession": "RF00005",
        "filters": {"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
    }
    # All CLI overrides None -> manifest values pass through.
    args = argparse.Namespace(min_seqs=None, max_gap_frac=None, max_sequences=None)
    assert module._resolve_filter_kwargs(entry, args) == {
        "min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500,
    }
    # CLI overrides applied.
    args = argparse.Namespace(min_seqs=10, max_gap_frac=0.9, max_sequences=100)
    assert module._resolve_filter_kwargs(entry, args) == {
        "min_seqs": 10, "max_gap_frac": 0.9, "max_sequences": 100,
    }
    # Manifest sub-object NOT mutated.
    assert entry["filters"]["min_seqs"] == 50
    assert entry["filters"]["max_gap_frac"] == 0.5
    assert entry["filters"]["max_sequences"] == 500


# -----------------------------------------------------------------------------
# Runtime torch-isolation regression
# -----------------------------------------------------------------------------

def test_download_only_still_torch_free(tmp_path):
    """--download-only path must not import torch at runtime.

    Complements the static grep-based tests above (test_no_top_level_torch_import
    and test_dry_run_does_not_have_top_level_torch_import) — those check the
    source text. This test verifies the ACTUAL import graph at runtime using
    `python -X importtime`, which emits `import time: ... <module>` lines on
    stderr for every import. A top-level function-scope call that eagerly
    imports torch (e.g. via `from nucleicbert.coevolution import CouplingScorer`)
    would slip past the grep test but fail here.

    Uses --dry-run so the subprocess exits fast (no HTTP, no disk IO).
    """
    env = dict(os.environ)
    # Make importtime output deterministic and unbuffered.
    env["PYTHONUNBUFFERED"] = "1"
    r = subprocess.run(
        [_PYTHON, "-X", "importtime", str(_SCRIPT_PATH),
         "--tier", "small", "--dry-run"],
        capture_output=True,
        text=True,
        cwd=str(_REPO_ROOT),
        env=env,
        check=False,
    )
    assert r.returncode == 0, (
        f"--download-only / --dry-run must exit 0; got {r.returncode}. "
        f"stderr tail: {r.stderr[-1000:]!r}"
    )
    # importtime lines look like: "import time: 123 | 456 |   torch"
    # Match whole-module torch (with trailing whitespace or end-of-line);
    # avoid false positives on 'nucleicbert.coevolution.scorer' etc.
    offending: list[str] = []
    for line in r.stderr.splitlines():
        if "import time:" not in line:
            continue
        # Split on '|' -> last field is the indented module name.
        parts = line.split("|")
        if len(parts) < 3:
            continue
        module = parts[-1].strip()
        # Match bare 'torch' OR any 'torch.<submodule>' whole-name import.
        if module == "torch" or module.startswith("torch."):
            offending.append(line)
    assert not offending, (
        "RUNTIME violation: scripts/run_pipeline.py --dry-run imported torch. "
        f"Offending importtime lines: {offending[:5]!r}"
    )
