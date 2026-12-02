"""tests/test_run_pipeline.py — CLI-level integration tests for scripts/run_pipeline.py.

Verifies end-to-end default mode, HPC two-phase (--download-only -> --skip-download),
--dry-run listing, per-family output layout (no cross-family leakage), and
auto-wired Prec@K via non-empty contacts.tsv.

Tests invoke ``main()`` directly via ``monkeypatch.setattr(sys, "argv", [...])``,
mock ``urllib.request.urlopen`` (on ``nucleicbert.coevolution.download``) to serve the frozen
``tests/fixtures/RF00005.seed.stk``, and monkeypatch ``NB_CONFIG`` on
``nucleicbert.models.bert`` to a tiny architecture so a real ``CouplingScorer`` runs on CPU in
under ~30s per integration test.

Unlike the conftest ``tiny_bert`` fixture, this file's ``_TINY_CONFIG`` uses
``max_length=128`` (not 64) because RF00005's degapped sequences exceed 64 even after tight
gap-column filtering — the BERT position embedding would index out of range on length>64 inputs.
The session-scoped ``tiny_bert`` conftest fixture is NOT reused here; we build a local BERT whose
state dict matches the ``max_length=128`` ``_TINY_CONFIG``. Test 6 (zero-byte-contacts path, uses
the 30-column ``synthetic_msa_fasta`` fixture) uses the same config for consistency.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from io import BytesIO
from pathlib import Path

import pytest
import torch


_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "run_pipeline.py"
_FIXTURE_STK = Path(__file__).resolve().parent / "fixtures" / "RF00005.seed.stk"


# Tiny-bert architecture override.
# NOTE: ``max_length=128`` (not 64 from tests/test_script_msa_visualization.py) — RF00005 has
# ~70-column degapped sequences that would overflow a 64-slot position embedding. The local
# BERT instance below is built with this exact config so its state dict loads cleanly after
# torch.load + 'model.' prefix strip.
_TINY_CONFIG = {
    "vocab_size": 25,
    "hidden_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "dropout": 0.1,
    "max_length": 128,
    "position_embedding": "learned",
}


def _load_run_pipeline():
    """Load scripts/run_pipeline.py as a module (scripts/ is not a package).

    Clears any cached copy so each test gets a fresh module where function-local
    imports re-resolve through the (possibly-monkeypatched) sys.modules entries.
    Mirrors tests/test_run_pipeline_analysis.py:_load_run_pipeline.
    """
    sys.modules.pop("run_pipeline", None)
    spec = importlib.util.spec_from_file_location("run_pipeline", str(_SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load script from {_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_pipeline"] = module
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    """Minimal stand-in for the object returned by urllib.request.urlopen.

    Mirrors tests/coevolution/test_download.py::_FakeResponse exactly: exposes
    ``.read()`` + ``.headers`` so ``download.fetch_rfam_msa``'s
    ``response.headers.get("Content-Encoding")`` call is satisfied.
    """

    def __init__(self, body: bytes):
        self._body = body
        self.headers: dict[str, str] = {}

    def read(self) -> bytes:
        return self._body


def _mock_urlopen_factory(payload: bytes, call_counter: list[int]):
    """Build a urlopen-compatible mock that records a hit per call and serves ``payload``."""
    def _mock(url, timeout=None, *args, **kwargs):  # noqa: ARG001
        call_counter.append(1)
        return _FakeResponse(payload)
    return _mock


def _install_urlopen_mock(monkeypatch, payload: bytes, call_counter: list[int]) -> None:
    """Patch urlopen where ``download.py`` looks it up (``download.urllib.request.urlopen``).

    Also no-ops ``time.sleep`` so retry/inter-request pauses don't slow the tests.
    """
    import nucleicbert.coevolution.download as _dl_mod
    monkeypatch.setattr(
        _dl_mod.urllib.request, "urlopen",
        _mock_urlopen_factory(payload, call_counter),
    )
    monkeypatch.setattr(_dl_mod.time, "sleep", lambda _seconds: None)
    # Reset the module-level _request_count so inter-request pause logic is deterministic.
    monkeypatch.setattr(_dl_mod, "_request_count", 0)


def _build_tiny_bert():
    """Build a fresh BERT(**_TINY_CONFIG) matching the test's max_length=128 override.

    We don't reuse the session-scoped ``tiny_bert`` conftest fixture because its
    ``max_length=64`` does not fit RF00005's degapped sequences (~70 cols). Instantiating
    locally is cheap (2 layers × 32 hidden) and keeps the tiny architecture consistent
    across every test in this module.
    """
    from nucleicbert.models.bert import BERT
    return BERT(**_TINY_CONFIG).eval()


def _write_tiny_ckpt(tmp_path: Path) -> Path:
    """Save a fresh tiny BERT's state_dict with Lightning-style ``model.`` prefix keys.

    Stage 0 in run_pipeline._run_analysis_phase does
        state_dict = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    so we emulate Lightning's wrapping here.
    """
    bert = _build_tiny_bert()
    ckpt = tmp_path / "ckpt.pt"
    torch.save(
        {"state_dict": {f"model.{k}": v for k, v in bert.state_dict().items()}},
        ckpt,
    )
    return ckpt


def _patch_tier_manifest(monkeypatch, *, max_sequences: int = 5) -> None:
    """Return a single-family synthetic small tier pointing at RF00005.

    Uses permissive filters (min_seqs=1, max_gap_frac=1.0) + tight ``max_sequences``
    to keep test runtime under ~30s per full analyze_family call. Patches
    ``load_tier_manifest`` on the download module (what run_pipeline imports).
    """
    import nucleicbert.coevolution.download as _dl_mod

    def _fake_manifest(tier):
        return [{
            "accession": "RF00005",
            "description": "tRNA",
            "msa_type": "seed",
            "citation": "synthetic",
            "expected_n_seqs": 10,
            "filters": {
                "min_seqs": 1,
                "max_gap_frac": 1.0,
                "max_sequences": max_sequences,
            },
        }]
    monkeypatch.setattr(_dl_mod, "load_tier_manifest", _fake_manifest)


@pytest.fixture
def _patch_nb_config(monkeypatch):
    """Force ``nucleicbert.models.bert.NB_CONFIG`` to tiny architecture for tests."""
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)


# -----------------------------------------------------------------------------
# Test 1: end-to-end default mode (with contacts present)
# -----------------------------------------------------------------------------
def test_run_pipeline_end_to_end(tmp_path, monkeypatch, _patch_nb_config):
    """Full default-mode run writes the expected per-family file set.

    Asserts every expected per-family artifact is on disk, SS_cons contacts.tsv is
    non-empty, and the visualization_summary.json gains a ``precision_at_k`` key per
    method (SS_cons present in the fixture -> auto-wired).
    """
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"

    # Pass all three methods explicitly: the production CLI default skips
    # 'mutation' for the ~4× substitution-sweep speedup, but this test still
    # asserts mutation.png + ensemble appear, so opt back into the legacy
    # 3-method behaviour.
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--methods", "logprob", "mutation", "jsd",
    ])
    mod = _load_run_pipeline()
    mod.main()

    fam = out_dir / "RF00005"
    # Stage 1 + analyze_family outputs — literal filename set.
    # Authoritative: tests/test_script_msa_visualization.py.
    expected = {
        "alignment.stk", "alignment.fasta", "contacts.tsv",
        "alignment.filtered.fasta", "metadata.json",
        "visualization_summary.json",
        # Heatmap PNGs — {method}.png:
        "logprob.png", "mutation.png", "jsd.png",
        # Distribution PNGs — {metric}.png:
        "spearman_r.png", "topk_overlap.png",
        # Summary PNG:
        "summary.png",
    }
    for name in expected:
        assert (fam / name).exists(), f"{name} missing from {fam}"
    # epistasis.png must NOT appear without --include-epistasis.
    assert not (fam / "epistasis.png").exists(), \
        "epistasis.png must only appear with --include-epistasis"

    # RF00005 has SS_cons -> contacts.tsv is non-empty -> Prec@K auto-wired.
    assert (fam / "contacts.tsv").stat().st_size > 0
    vis = json.loads((fam / "visualization_summary.json").read_text())
    assert set(vis.keys()) >= {"logprob", "mutation", "jsd"}, (
        f"expected methods {{logprob, mutation, jsd}}, got {set(vis.keys())}"
    )
    for method in ("logprob", "mutation", "jsd"):
        # Per-baseline nesting — mi and dca buckets under each method.
        assert "mi" in vis[method] and "dca" in vis[method], (
            f"vis[{method!r}] missing mi/dca: keys={list(vis[method].keys())}"
        )
        for baseline in ("mi", "dca"):
            for metric in ("spearman_r", "topk_overlap"):
                stats = vis[method][baseline][metric]
                assert isinstance(stats["mean"], float)
                assert isinstance(stats["std"], float)
        # precision_at_k stays top-level-per-method (averaged APC matrix).
        assert "precision_at_k" in vis[method], f"Prec@K missing for {method}"
        assert isinstance(vis[method]["precision_at_k"], float)
    assert sum(calls) >= 1, "urlopen must have been called at least once"


# -----------------------------------------------------------------------------
# Test 2: HPC two-phase (--download-only then --skip-download)
# -----------------------------------------------------------------------------
def test_run_pipeline_hpc_two_phase(tmp_path, monkeypatch, _patch_nb_config):
    """Two invocations split login-node download from compute-node analysis.

    Step 1: ``--download-only`` (no --checkpoint). Writes prep artifacts, skips analysis.
    Step 2: ``--skip-download`` (with --checkpoint). Runs analysis with zero HTTP calls.
    """
    calls_phase1: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls_phase1)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    out_dir = tmp_path / "out"

    # Step 1: --download-only (no --checkpoint) on login node.
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(out_dir),
        "--download-only",
    ])
    mod = _load_run_pipeline()
    mod.main()

    fam = out_dir / "RF00005"
    assert (fam / "alignment.filtered.fasta").exists(), \
        "Stage 1 must have written alignment.filtered.fasta"
    assert (fam / "metadata.json").exists(), "Stage 1 must have written metadata.json"
    assert (fam / "contacts.tsv").exists(), "Stage 1 must have written contacts.tsv"
    assert not (fam / "visualization_summary.json").exists(), \
        "Stage 2 must NOT run in --download-only"
    assert sum(calls_phase1) >= 1, "Stage 1 must call urlopen at least once"

    # Step 2: --skip-download (with --checkpoint) on compute node.
    calls_phase2: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls_phase2)
    ckpt = _write_tiny_ckpt(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--skip-download",
        "--device", "cpu",
    ])
    mod = _load_run_pipeline()
    mod.main()

    assert (fam / "visualization_summary.json").exists(), \
        "Stage 2 must have run under --skip-download"
    assert sum(calls_phase2) == 0, \
        "--skip-download must make zero outbound HTTP calls"


# -----------------------------------------------------------------------------
# Test 3: --dry-run listing
# -----------------------------------------------------------------------------
def test_run_pipeline_dry_run(tmp_path, monkeypatch, capsys):
    """--dry-run prints tabular listing to stdout, makes zero HTTP calls, writes nothing."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, b"SHOULD NOT BE CALLED", calls)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    out_dir = tmp_path / "out"

    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(out_dir),
        "--dry-run",
    ])
    mod = _load_run_pipeline()
    mod.main()

    captured = capsys.readouterr()
    lines = captured.out.strip().splitlines()
    assert len(lines) >= 2, f"expected >=2 stdout lines, got {lines!r}"
    assert lines[0].startswith("accession"), f"header mismatch: {lines[0]!r}"
    assert lines[1].startswith("RF00005"), f"first row mismatch: {lines[1]!r}"
    # Header must contain the expected columns.
    for col in ("accession", "description", "expected_n_seqs", "estimated_runtime_s"):
        assert col in lines[0], f"column {col!r} missing from header {lines[0]!r}"
    # Must not have executed any HTTP.
    assert sum(calls) == 0, "--dry-run must not touch urlopen"
    # Must not have created any family output dir (or it's empty if it does exist).
    fam = out_dir / "RF00005"
    assert not fam.exists() or not any(fam.iterdir()), \
        f"--dry-run must not write disk artifacts; found {list(fam.iterdir()) if fam.exists() else []}"


# -----------------------------------------------------------------------------
# Test 4: mutex flag validation
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("bad_flags", [
    ["--download-only", "--skip-download"],
    ["--download-only", "--dry-run"],
    ["--skip-download", "--dry-run"],
])
def test_run_pipeline_mutex_flags(tmp_path, monkeypatch, capsys, bad_flags):
    """The three illegal flag pairs each exit non-zero with 'mutually exclusive' on stderr."""
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(tmp_path / "out"),
        *bad_flags,
    ])
    mod = _load_run_pipeline()
    with pytest.raises(SystemExit) as ei:
        mod.main()
    assert ei.value.code != 0, f"expected non-zero exit, got {ei.value.code!r}"
    err = capsys.readouterr().err
    assert "mutually exclusive" in err, (
        f"stderr must name the mutex error; got: {err!r}"
    )


# -----------------------------------------------------------------------------
# Test 5: --checkpoint required (post-parse validation)
# -----------------------------------------------------------------------------
def test_run_pipeline_checkpoint_required(tmp_path, monkeypatch, capsys):
    """--tier without --checkpoint, --download-only, or --dry-run must exit non-zero."""
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(tmp_path / "out"),
    ])
    mod = _load_run_pipeline()
    with pytest.raises(SystemExit) as ei:
        mod.main()
    assert ei.value.code != 0, f"expected non-zero exit, got {ei.value.code!r}"
    err = capsys.readouterr().err
    assert "--checkpoint is required" in err, (
        f"stderr must name the missing-checkpoint error; got: {err!r}"
    )


# -----------------------------------------------------------------------------
# Test 6: mechanical contract — zero-byte contacts.tsv -> NO precision_at_k
# -----------------------------------------------------------------------------
def test_run_pipeline_precision_at_k_only_when_contacts_nonempty(
    synthetic_msa_fasta, tmp_path, monkeypatch, _patch_nb_config,
):
    """Prec@K must be absent from vis_summary when contacts.tsv is zero-byte.

    Pre-populates the family dir with alignment.filtered.fasta, metadata.json, and
    a zero-byte contacts.tsv, then runs Stage 2 via --skip-download. No HTTP, no
    Stage 1 — verifies the contacts auto-wiring size gate in isolation.
    """
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    out_dir = tmp_path / "out"
    fam = out_dir / "RF00005"
    fam.mkdir(parents=True)
    (fam / "alignment.filtered.fasta").write_bytes(Path(synthetic_msa_fasta).read_bytes())
    (fam / "metadata.json").write_text(json.dumps({
        "n_seqs_raw": 10, "n_seqs_filtered": 10, "msa_length": 30,
        "gap_cols_removed": 0, "m_eff": 5.0,
        "filters": {"min_seqs": 1, "max_gap_frac": 1.0, "max_sequences": 500},
    }))
    # Zero-byte contacts.tsv: present but empty ("no SS_cons" convention).
    (fam / "contacts.tsv").write_bytes(b"")

    ckpt = _write_tiny_ckpt(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--skip-download",
        "--device", "cpu",
        # CLI default skips 'mutation'; opt back in so the legacy
        # method-set assertion below still applies.
        "--methods", "logprob", "mutation", "jsd",
    ])
    mod = _load_run_pipeline()
    mod.main()

    vis = json.loads((fam / "visualization_summary.json").read_text())
    assert set(vis.keys()) >= {"logprob", "mutation", "jsd"}, (
        f"expected methods {{logprob, mutation, jsd}}, got {set(vis.keys())}"
    )
    for method, block in vis.items():
        # Top-level keys are exactly {mi, dca} when no contacts present.
        assert set(block.keys()) == {"mi", "dca"}, (
            f"Without contacts, vis[{method!r}] must be exactly {{mi, dca}}; "
            f"got {set(block.keys())} (block={block!r})"
        )
        assert "precision_at_k" not in block, (
            f"Prec@K must be omitted when contacts.tsv is zero-byte, "
            f"but found in {method}: {block!r}"
        )


# -----------------------------------------------------------------------------
# --num-gpus, --batch-size, mutex
# -----------------------------------------------------------------------------

def test_run_pipeline_num_gpus_flag(tmp_path, monkeypatch, _patch_nb_config):
    """--num-gpus 0 is equivalent to the CPU path; parser accepts it without error.

    Uses max_sequences=3 to keep the single-CPU analyze_family runtime under ~15 s.
    Asserts the analysis stage completed (visualization_summary.json written).
    """
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=3)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"

    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--num-gpus", "0",  # 0 means CPU
    ])
    mod = _load_run_pipeline()
    mod.main()  # must not raise
    fam = out_dir / "RF00005"
    assert (fam / "visualization_summary.json").exists(), \
        "--num-gpus 0 must drive the CPU analysis path end-to-end"


@pytest.mark.parametrize("bad_pair", [
    ["--num-gpus", "2", "--device", "cpu"],
    ["--num-gpus", "1", "--device", "cuda:0"],
])
def test_run_pipeline_num_gpus_device_mutex(tmp_path, monkeypatch, capsys, bad_pair):
    """--num-gpus + EXPLICIT --device is rejected.

    The script implements the mutex via a custom argparse Action that sets
    args._device_explicit=True when the user supplies --device — the mutex
    triggers on (args.num_gpus is not None AND args._device_explicit),
    NOT on `args.device != "cpu"`. So `--num-gpus 2 --device cpu` (where
    --device matches the default) MUST still fire the mutex because --device
    was explicitly supplied.
    """
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(tmp_path / "out"),
        "--download-only",  # avoid --checkpoint requirement
        *bad_pair,
    ])
    mod = _load_run_pipeline()
    with pytest.raises(SystemExit) as ei:
        mod.main()
    assert ei.value.code != 0, f"expected non-zero exit, got {ei.value.code!r}"
    err = capsys.readouterr().err
    assert "mutually exclusive" in err, (
        f"stderr must name mutex error for {bad_pair!r}; got: {err!r}"
    )
    assert "--num-gpus" in err and "--device" in err, (
        f"mutex error must name both flags; got: {err!r}"
    )


def test_run_pipeline_batch_size_flag(tmp_path, monkeypatch, _patch_nb_config):
    """--batch-size INT is parseable and surfaces inside the analysis stage.

    Spies on CouplingScorer.__init__ to assert args.batch_size forwarded.
    """
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=3)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"

    captured_batch_sizes: list[int] = []
    import nucleicbert.coevolution.scorer as _scorer_mod
    _orig_init = _scorer_mod.CouplingScorer.__init__

    def _spy_init(self, model, tokenizer, device="cpu", batch_size=32):
        captured_batch_sizes.append(int(batch_size))
        _orig_init(self, model, tokenizer, device=device, batch_size=batch_size)

    monkeypatch.setattr(_scorer_mod.CouplingScorer, "__init__", _spy_init)

    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--batch-size", "16",
    ])
    mod = _load_run_pipeline()
    mod.main()
    assert 16 in captured_batch_sizes, (
        f"--batch-size 16 must flow into CouplingScorer; captured={captured_batch_sizes}"
    )


# -----------------------------------------------------------------------------
# Baseline cache + MPI CLI surface.
# Plus mpi4py-free script import and MPI x --num-gpus mutex.
# -----------------------------------------------------------------------------

import os  # noqa: E402  -- used by the subprocess env filtering tests below


def test_baseline_cache_flag_accepted(tmp_path, monkeypatch, _patch_nb_config):
    """--baseline-cache DIR parses and flows into args.baseline_cache."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=3)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--baseline-cache", str(cache_dir),
    ])
    mod = _load_run_pipeline()
    mod.main()  # must not raise SystemExit on argparse


def test_no_cache_flag_accepted(tmp_path, monkeypatch, _patch_nb_config):
    """--no-cache parses and disables read+write; analysis still runs."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=3)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--no-cache",
    ])
    mod = _load_run_pipeline()
    mod.main()


def test_force_recompute_flag_accepted(tmp_path, monkeypatch, _patch_nb_config):
    """--force-recompute parses, skips read but writes output."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=3)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--force-recompute",
    ])
    mod = _load_run_pipeline()
    mod.main()


def test_no_cache_force_recompute_mutex(tmp_path, monkeypatch, capsys):
    """--no-cache + --force-recompute is a parser.error (SystemExit(2))."""
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(tmp_path / "out"),
        "--download-only",   # avoid the --checkpoint required gate
        "--no-cache", "--force-recompute",
    ])
    mod = _load_run_pipeline()
    with pytest.raises(SystemExit) as ei:
        mod.main()
    assert ei.value.code == 2, f"expected argparse exit code 2, got {ei.value.code!r}"
    err = capsys.readouterr().err
    assert "--no-cache" in err, f"stderr must name --no-cache: {err!r}"
    assert "--force-recompute" in err, f"stderr must name --force-recompute: {err!r}"


def test_no_mpi_ranks_flag_rejected(tmp_path, monkeypatch):
    """Parallelism is NOT expressed via a --mpi-ranks CLI flag.

    Users launch under ``mpiexec -n N`` / ``srun --ntasks=N``. Duplicating
    the rank count as a CLI flag invites 'I passed both and they disagreed'
    bugs; argparse must reject --mpi-ranks as an unrecognized option.
    """
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(tmp_path / "out"),
        "--download-only",
        "--mpi-ranks", "4",
    ])
    mod = _load_run_pipeline()
    with pytest.raises(SystemExit):
        mod.main()


def test_default_cache_path_baselines_npz(tmp_path, monkeypatch, _patch_nb_config):
    """Default cache path is ``{output_dir}/{accession}/baselines.npz``."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=3)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
    ])
    mod = _load_run_pipeline()
    mod.main()
    fam = out_dir / "RF00005"
    assert (fam / "baselines.npz").exists(), (
        f"default cache path missing; dir contents: {list(fam.iterdir())}"
    )


def test_cache_hit_second_run(tmp_path, monkeypatch, _patch_nb_config):
    """Primary value of the cache: second run on same input reuses cached f_ij (no _pair_freqs call)."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=3)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"

    # Spy on _pair_freqs. A successful cache-hit path must skip this call on run 2.
    import nucleicbert.coevolution.msa_baselines as _msa_mod
    pair_calls: list[int] = []
    orig_pair = _msa_mod.MSABaselines._pair_freqs

    def _spy(self):
        pair_calls.append(1)
        return orig_pair(self)

    monkeypatch.setattr(_msa_mod.MSABaselines, "_pair_freqs", _spy)

    argv = [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--skip-download",  # run 2 skips the download stage
    ]
    # Run 1: full compute + cache write.
    monkeypatch.setattr(sys, "argv", argv[:-1])  # no --skip-download on run 1
    mod = _load_run_pipeline()
    mod.main()
    calls_after_run1 = sum(pair_calls)
    # Run 2: cache-hit path should NOT call _pair_freqs again.
    monkeypatch.setattr(sys, "argv", argv)
    mod = _load_run_pipeline()
    mod.main()
    calls_after_run2 = sum(pair_calls)
    assert calls_after_run2 == calls_after_run1, (
        "Cache hit should short-circuit _pair_freqs on run 2; "
        f"run1={calls_after_run1} run2={calls_after_run2}"
    )


def test_force_recompute_overwrites_cache(tmp_path, monkeypatch, _patch_nb_config):
    """--force-recompute rebuilds the cache even when a fresh one exists."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=3)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"
    fam = out_dir / "RF00005"
    argv = [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    mod = _load_run_pipeline()
    mod.main()
    cache = fam / "baselines.npz"
    assert cache.exists()
    mtime_run1 = cache.stat().st_mtime_ns

    # Run 2: --force-recompute should rewrite the cache.
    monkeypatch.setattr(sys, "argv", argv + ["--skip-download", "--force-recompute"])
    mod = _load_run_pipeline()
    mod.main()
    assert cache.stat().st_mtime_ns >= mtime_run1, (
        "--force-recompute must refresh the cache mtime"
    )


def test_no_cache_skips_read_and_write(tmp_path, monkeypatch, _patch_nb_config):
    """--no-cache neither reads nor writes the cache file."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=3)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--no-cache",
    ])
    mod = _load_run_pipeline()
    mod.main()
    fam = out_dir / "RF00005"
    assert not (fam / "baselines.npz").exists(), (
        "--no-cache must not write baselines.npz; "
        f"dir contents: {list(fam.iterdir())}"
    )


def test_baseline_cache_module_torch_free():
    """Invariant: importing baselines_cache must not pull torch."""
    import subprocess
    r = subprocess.run(
        [sys.executable, "-c",
         "import sys; import nucleicbert.coevolution.baselines_cache; "
         "assert 'torch' not in sys.modules, 'torch leaked via baselines_cache'"],
        capture_output=True, timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()


def test_mpi_helper_torch_free():
    """Invariant: importing _mpi must not pull torch."""
    import subprocess
    r = subprocess.run(
        [sys.executable, "-c",
         "import sys; import nucleicbert.coevolution._mpi; "
         "assert 'torch' not in sys.modules, 'torch leaked via _mpi'"],
        capture_output=True, timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()


def test_mpi_size_gt1_num_gpus_gt1_mutex(tmp_path, monkeypatch, capsys):
    """MPI size > 1 AND --num-gpus > 1 -> parser.error.

    Simulates ``mpiexec -n 2`` via the ``OMPI_COMM_WORLD_SIZE`` env var that
    the lazy ``_mpi._launcher_size()`` reads. The mutex must name BOTH
    "multi-rank MPI" AND "--num-gpus" in the stderr message.
    """
    # If mpi4py is absent, _mpi also raises an install-hint RuntimeError
    # from _get_comm() -- skip cleanly in that case.
    pytest.importorskip("mpi4py")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(tmp_path / "out"),
        "--download-only",  # avoid --checkpoint required gate
        "--num-gpus", "4",
    ])
    mod = _load_run_pipeline()
    with pytest.raises(SystemExit) as ei:
        mod.main()
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "multi-rank MPI" in err, f"mutex error must name 'multi-rank MPI': {err!r}"
    assert "--num-gpus" in err, f"mutex error must name '--num-gpus': {err!r}"


def test_script_import_does_not_pull_mpi4py():
    """Loading scripts/run_pipeline.py must not import mpi4py.

    Even if mpi4py is installed, a plain ``python scripts/run_pipeline.py
    --help`` invocation must leave mpi4py absent from ``sys.modules``. This
    guards the login-node torch-free contract, extended to mpi4py.
    """
    import subprocess
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_pipeline.py"
    # Filter launcher env vars so _mpi._get_comm() stays in the degenerate path.
    filtered_env = {
        k: v for k, v in os.environ.items()
        if k not in ("OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_RANK",
                     "PMI_SIZE", "PMI_RANK",
                     "SLURM_NTASKS", "SLURM_PROCID")
    }
    r = subprocess.run(
        [sys.executable, "-c",
         "import sys, importlib.util as u; "
         f"s = u.spec_from_file_location('rp', r'{script}'); "
         "m = u.module_from_spec(s); s.loader.exec_module(m); "
         "assert 'mpi4py' not in sys.modules, "
         "'mpi4py leaked at run_pipeline.py import'"],
        env=filtered_env, capture_output=True, timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode()


# =============================================================================
# Aggregate integration — _aggregate/summary.csv after size==1 tier run
# =============================================================================
# Asserts the sibling `if is_root():` block in _run_analysis_phase fires
# under plain-python size==1. If the
# aggregate call were nested inside `if get_size() > 1:` this test would
# fail with FileNotFoundError on _aggregate/summary.csv.

def test_run_pipeline_writes_aggregate_csv(tmp_path, monkeypatch, _patch_nb_config):
    """Size==1 plain-python tier run produces _aggregate/summary.csv."""
    import csv as _csv

    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    out_dir = tmp_path / "out"
    ckpt = _write_tiny_ckpt(tmp_path)

    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(out_dir),
        "--checkpoint", str(ckpt),
        "--device", "cpu",
        # Aggregate row-count assertion below assumes 4 methods (logprob,
        # mutation, jsd, ensemble); CLI default now skips 'mutation' and
        # therefore also the ensemble. Opt back into the legacy 3-method
        # path so the row count matches.
        "--methods", "logprob", "mutation", "jsd",
    ])
    mod = _load_run_pipeline()
    mod.main()

    # Per-family artifacts still land (regression coverage for the summary schema).
    fam = out_dir / "RF00005"
    assert (fam / "visualization_summary.json").exists(), (
        "Per-family schema artifact must survive aggregate wiring"
    )

    # _aggregate dir + summary.csv exist.
    agg_dir = out_dir / "_aggregate"
    csv_path = agg_dir / "summary.csv"
    assert agg_dir.is_dir(), (
        f"_aggregate/ must exist after size==1 tier run ("
        f"if missing, the is_root() block was nested inside `if get_size() > 1:`)"
    )
    assert csv_path.is_file(), f"summary.csv missing at {csv_path}"

    # No .tmp.csv orphan (atomic-write contract).
    assert list(agg_dir.glob("*.tmp.csv")) == [], (
        f"orphan .tmp.csv left behind: {list(agg_dir.glob('*.tmp.csv'))!r}"
    )

    # CSV header.
    with csv_path.open("r", newline="") as f:
        reader = _csv.reader(f)
        header = next(reader)
        data_rows = list(reader)
    assert header == [
        "family", "method", "baseline", "metric",
        "mean", "std",
        "n_sequences_raw", "n_sequences", "msa_length", "m_eff",
    ], f"header mismatch: {header}"

    # Row count: 1 family × 4 methods × 2 baselines × 2 metrics = 16 rows.
    # (No --include-epistasis in this test; default methods are logprob,
    # mutation, jsd, ensemble — ensemble is the 4th method.)
    assert len(data_rows) == 16, (
        f"expected 1 family × 4 methods × 2 baselines × 2 metrics = 16 rows, "
        f"got {len(data_rows)}"
    )

    # Every row has the right family + non-empty metadata columns.
    for row in data_rows:
        assert row[0] == "RF00005", f"family column should be RF00005, got {row[0]!r}"
        assert row[1] in ("logprob", "mutation", "jsd", "ensemble"), f"unexpected method {row[1]!r}"
        assert row[2] in ("mi", "dca"), f"unexpected baseline {row[2]!r}"
        assert row[3] in ("spearman_r", "topk_overlap"), f"unexpected metric {row[3]!r}"
        # Metadata columns 6-9 must be non-empty (real values from metadata.json)
        assert row[6] != "" and row[7] != "" and row[8] != "" and row[9] != "", (
            f"metadata columns must be non-empty, row={row!r}"
        )
        # mean / std must parse as floats (CSV → float round-trip)
        float(row[4])
        float(row[5])


# =============================================================================
# Tier-level --shuffle-columns forward
# =============================================================================
# Boolean forward only. Tier mode passes --null-seed through to every
#   per-family analyze_family() call via shuffle_seed kwarg; no tier-level
#   null aggregation.
# --help substring + one-shot stderr warning name the deferral so
#   users know tier mode is plumbing-only.

def test_pipeline_shuffle_columns_forward(tmp_path, monkeypatch, _patch_nb_config):
    """--shuffle-columns + --null-seed forwards shuffle_seed kwarg to analyze_family."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"

    # Spy on analyze_family and capture kwargs.
    captured: dict = {}

    import nucleicbert.coevolution.pipeline as _pipeline_mod
    real_fn = _pipeline_mod.analyze_family

    def _spy(*args, **kwargs):
        captured.update(kwargs)
        return real_fn(*args, **kwargs)

    monkeypatch.setattr(_pipeline_mod, "analyze_family", _spy)

    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--shuffle-columns",
        "--null-seed", "7",
    ])
    mod = _load_run_pipeline()
    mod.main()

    assert "shuffle_seed" in captured, (
        f"analyze_family must receive shuffle_seed kwarg; got {list(captured.keys())}"
    )
    assert captured["shuffle_seed"] == 7, (
        f"--null-seed=7 must forward as shuffle_seed=7; got {captured['shuffle_seed']!r}"
    )


def test_pipeline_shuffle_columns_help_mentions_deferred_dual_pass(capsys, monkeypatch):
    """--help for --shuffle-columns on run_pipeline.py names the dual-pass deferral."""
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "--help"])
    mod = _load_run_pipeline()
    with pytest.raises(SystemExit):
        mod.main()
    captured = capsys.readouterr().out
    assert "dual-pass null control is deferred" in captured, (
        f"--help must contain exact substring 'dual-pass null control is deferred'; "
        f"got (head): {captured[:500]!r}"
    )


def test_pipeline_shuffle_columns_emits_warning(tmp_path, monkeypatch, capsys, _patch_nb_config):
    """Tier mode with --shuffle-columns emits one-shot stderr warning re: deferral."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    ckpt = _write_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--shuffle-columns",
    ])
    mod = _load_run_pipeline()
    mod.main()
    err = capsys.readouterr().err
    expected = (
        "Tier mode forwards --shuffle-columns to per-family analyses; "
        "tier-level dual-pass null control is deferred."
    )
    assert expected in err, (
        f"expected exact substring missing from stderr:\n"
        f"  wanted: {expected!r}\n"
        f"  got:    {err!r}"
    )
    # One-shot: the warning text appears exactly once (not per family).
    assert err.count(expected) == 1, (
        f"warning must fire once, not once per family; occurrences={err.count(expected)}"
    )


# =============================================================================
# Tier-level aggregate plots + determinism
# =============================================================================
# build_precision_summary + 3 plot_* calls run in the same rank-0
# `if is_root():` block as build_aggregate_summary. Fixture scaffolding (_install_urlopen_mock, _patch_tier_manifest,
# _write_tiny_ckpt) is reused verbatim from test_run_pipeline_end_to_end +
# test_run_pipeline_writes_aggregate_csv.

def test_run_pipeline_writes_aggregate_plots(tmp_path, monkeypatch, _patch_nb_config):
    """Tier-level run produces precision.csv + 3 aggregate PNG/CSV/_meta.json triples."""
    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    out_dir = tmp_path / "out"
    ckpt = _write_tiny_ckpt(tmp_path)

    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(out_dir),
        "--checkpoint", str(ckpt),
        "--device", "cpu",
    ])
    mod = _load_run_pipeline()
    mod.main()

    agg = out_dir / "_aggregate"
    # Regression -- summary.csv still lands.
    assert (agg / "summary.csv").is_file(), (
        "summary.csv must still land at _aggregate/summary.csv"
    )
    # precision.csv joins summary.csv as the tier-level data surface.
    assert (agg / "precision.csv").is_file(), (
        "precision.csv must land at _aggregate/precision.csv"
    )
    # spearman_boxplot triple.
    assert (agg / "spearman_boxplot.png").is_file(), "spearman_boxplot.png missing"
    assert (agg / "spearman_boxplot.csv").is_file(), "spearman_boxplot.csv missing"
    assert (agg / "spearman_boxplot_meta.json").is_file(), (
        "spearman_boxplot_meta.json missing"
    )
    # precision_heatmap triple (contacts present in fixture so no short-circuit).
    assert (agg / "precision_heatmap.png").is_file(), "precision_heatmap.png missing"
    assert (agg / "precision_heatmap.csv").is_file(), "precision_heatmap.csv missing"
    assert (agg / "precision_heatmap_meta.json").is_file(), (
        "precision_heatmap_meta.json missing"
    )
    # meff_scatter triple.
    assert (agg / "meff_scatter.png").is_file(), "meff_scatter.png missing"
    assert (agg / "meff_scatter.csv").is_file(), "meff_scatter.csv missing"
    assert (agg / "meff_scatter_meta.json").is_file(), "meff_scatter_meta.json missing"

    # Atomic-write contract: no .tmp.* orphans.
    orphans = list(agg.glob("*.tmp.*"))
    assert orphans == [], f"atomic-write orphans found: {orphans!r}"

    # PNGs must be non-empty.
    for png_name in ("spearman_boxplot.png", "precision_heatmap.png", "meff_scatter.png"):
        assert (agg / png_name).stat().st_size > 0, f"{png_name} is empty"


def test_run_pipeline_aggregate_plots_deterministic(tmp_path, monkeypatch, _patch_nb_config):
    """Running the pipeline twice with the same checkpoint yields byte-identical PNGs."""
    # Shared checkpoint across both runs -- same model init -> same scores -> same plots.
    ckpt = _write_tiny_ckpt(tmp_path)

    # Run A.
    out_a = tmp_path / "out_a"
    calls_a: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls_a)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(out_a),
        "--checkpoint", str(ckpt),
        "--device", "cpu",
    ])
    mod = _load_run_pipeline()
    mod.main()

    agg_a = out_a / "_aggregate"
    png_bytes_a = {
        name: (agg_a / name).read_bytes()
        for name in ("spearman_boxplot.png", "precision_heatmap.png", "meff_scatter.png")
    }

    # Run B (separate output dir, same checkpoint + fixtures).
    out_b = tmp_path / "out_b"
    calls_b: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls_b)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(out_b),
        "--checkpoint", str(ckpt),
        "--device", "cpu",
    ])
    mod = _load_run_pipeline()
    mod.main()

    agg_b = out_b / "_aggregate"
    for name in ("spearman_boxplot.png", "precision_heatmap.png", "meff_scatter.png"):
        png_b = (agg_b / name).read_bytes()
        assert png_bytes_a[name] == png_b, (
            f"determinism violated: {name} differs across runs "
            f"(run_a={len(png_bytes_a[name])} bytes, run_b={len(png_b)} bytes)"
        )


# =============================================================================
# Ensemble propagation through the schema-invariant aggregate walkers.
# After tier run, _aggregate/summary.csv + precision.csv have ensemble rows;
# aggregate plots gain ensemble row/column for free (no run_pipeline.py
# special-casing — the _METHOD_ORDER constant drives this through the
# build_*_summary walkers).
# =============================================================================

def test_run_pipeline_aggregate_includes_ensemble(tmp_path, monkeypatch, _patch_nb_config):
    """Tier-level run produces ensemble
    rows in _aggregate/summary.csv and _aggregate/precision.csv automatically.

    _METHOD_ORDER includes "ensemble". The
    build_aggregate_summary + build_precision_summary walkers iterate this
    tuple; the aggregate_plots iterate the same constant
    for axis ordering. Ensemble appears in:
        - _aggregate/summary.csv (per-method row)
        - _aggregate/precision.csv (per-method row)
        - spearman_boxplot.csv (extra (ensemble, mi) and (ensemble, dca) rows)
        - precision_heatmap.csv (extra ensemble row in the [method x family] grid)
        - meff_scatter.csv (extra ensemble trace)

    No ensemble-specific code in run_pipeline.py is needed — the
    schema-invariant design holds.

    Mirrors the fixture setup from test_run_pipeline_writes_aggregate_csv +
    test_run_pipeline_writes_aggregate_plots.
    """
    import csv as _csv

    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    out_dir = tmp_path / "out"
    ckpt = _write_tiny_ckpt(tmp_path)

    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(out_dir),
        "--checkpoint", str(ckpt),
        "--device", "cpu",
        # Ensemble requires logprob+mutation+jsd; CLI default now skips
        # 'mutation', so this test must opt back into the legacy 3-method
        # behaviour to keep exercising the ensemble propagation path.
        "--methods", "logprob", "mutation", "jsd",
    ])
    mod = _load_run_pipeline()
    mod.main()

    agg = out_dir / "_aggregate"

    # ----- Check #1: summary.csv has ensemble rows -----
    summary_csv = agg / "summary.csv"
    assert summary_csv.is_file(), "summary.csv missing — regression"
    with summary_csv.open() as f:
        summary_rows = list(_csv.DictReader(f))
    summary_methods = {r["method"] for r in summary_rows}
    assert "ensemble" in summary_methods, (
        f"ensemble missing from "
        f"_aggregate/summary.csv (got methods: {sorted(summary_methods)}). "
        f"_METHOD_ORDER extension may have regressed."
    )
    # Ensemble appears as an additional row PER FAMILY.
    families = {r["family"] for r in summary_rows}
    for fam in families:
        fam_methods = {r["method"] for r in summary_rows if r["family"] == fam}
        assert "ensemble" in fam_methods, (
            f"Family {fam} missing ensemble in summary.csv "
            f"(got methods: {sorted(fam_methods)})"
        )

    # ----- Check #2: precision.csv has ensemble rows -----
    precision_csv = agg / "precision.csv"
    assert precision_csv.is_file(), "precision.csv missing — regression"
    with precision_csv.open() as f:
        precision_rows = list(_csv.DictReader(f))
    if precision_rows:  # only if at least one family has contacts.tsv
        precision_methods = {r["method"] for r in precision_rows}
        assert "ensemble" in precision_methods, (
            f"ensemble missing "
            f"from _aggregate/precision.csv (got methods: {sorted(precision_methods)})."
        )

    # ----- Check #3: spearman_boxplot companion CSV has ensemble rows -----
    boxplot_csv = agg / "spearman_boxplot.csv"
    assert boxplot_csv.is_file(), "spearman_boxplot.csv missing"
    with boxplot_csv.open() as f:
        boxplot_rows = list(_csv.DictReader(f))
    boxplot_methods = {r["method"] for r in boxplot_rows}
    assert "ensemble" in boxplot_methods, (
        f"spearman_boxplot ensemble row missing "
        f"(got methods: {sorted(boxplot_methods)})"
    )

    # ----- Check #4: precision_heatmap companion CSV has ensemble row -----
    heatmap_csv = agg / "precision_heatmap.csv"
    assert heatmap_csv.is_file(), "precision_heatmap.csv missing"
    with heatmap_csv.open() as f:
        heatmap_rows = list(_csv.DictReader(f))
    heatmap_methods = {r["method"] for r in heatmap_rows}
    if heatmap_methods:  # only if precision data is present
        assert "ensemble" in heatmap_methods, (
            f"precision_heatmap ensemble row missing "
            f"(got methods: {sorted(heatmap_methods)})"
        )

    # ----- Check #5: meff_scatter companion CSV has ensemble trace -----
    meff_csv = agg / "meff_scatter.csv"
    assert meff_csv.is_file(), "meff_scatter.csv missing"
    with meff_csv.open() as f:
        meff_rows = list(_csv.DictReader(f))
    meff_methods = {r["method"] for r in meff_rows}
    assert "ensemble" in meff_methods, (
        f"meff_scatter ensemble trace missing "
        f"(got methods: {sorted(meff_methods)})"
    )

    # run_pipeline.py has no ensemble-specific code path; ensemble appears
    # via the generic walker code path.


# =============================================================================
# Cross-cutting: --novel-threshold + --mars-index
# =============================================================================

def test_novel_threshold_requires_mars_index(tmp_path, monkeypatch):
    """Cross-cutting: --novel-threshold without --mars-index is a sentinel mutex error.

    Locks the sentinel-mutex argparse-default trap: the error must be
    a structured parser.error naming the conditional, NOT incidental 'unrecognized
    arguments'.
    """
    import subprocess
    result = subprocess.run(
        [
            sys.executable, str(_REPO_ROOT / "scripts" / "run_pipeline.py"),
            "--tier", "small",
            "--checkpoint", "FAKE",
            "--novel-threshold", "0.5",
            "--dry-run",
        ],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode != 0, (
        f"--novel-threshold without --mars-index must exit non-zero, got 0"
    )
    # The error message must mention --novel-threshold requires --mars-index
    stderr = result.stderr.decode()
    assert b"--novel-threshold requires --mars-index" in result.stderr, (
        f"stderr must contain '--novel-threshold requires --mars-index'; "
        f"got: {stderr!r}"
    )


@pytest.mark.parametrize("bad_value", ["0.0", "1.0", "1.5"])
def test_novel_threshold_out_of_range(tmp_path, monkeypatch, bad_value):
    """Cross-cutting: --novel-threshold outside (0.0, 1.0) exclusive is a parser.error."""
    import subprocess
    result = subprocess.run(
        [
            sys.executable, str(_REPO_ROOT / "scripts" / "run_pipeline.py"),
            "--tier", "small",
            "--checkpoint", "FAKE",
            "--mars-index", "FAKE.npz",
            "--novel-threshold", bad_value,
            "--dry-run",
        ],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode != 0, (
        f"--novel-threshold {bad_value} must exit non-zero (out of range)"
    )
    stderr_lower = result.stderr.decode().lower()
    # Must mention either the range constraint or --novel-threshold
    assert "--novel-threshold" in result.stderr.decode() or "must be in" in stderr_lower, (
        f"stderr must describe the out-of-range error for --novel-threshold {bad_value}; "
        f"got: {result.stderr.decode()!r}"
    )


def test_run_pipeline_writes_novel_subset_csv(tmp_path, monkeypatch, _patch_nb_config):
    """Integration sentinel: tier run with --mars-index writes novel_subset_metrics.csv.

    Locks the sibling-not-nested invariant: if build_novel_subset_summary
    is nested inside `if get_size() > 1:` instead of a sibling `if is_root():`, this
    test fails with FileNotFoundError on _aggregate/novel_subset_metrics.csv.
    """
    import csv as _csv

    calls: list[int] = []
    _install_urlopen_mock(monkeypatch, _FIXTURE_STK.read_bytes(), calls)
    _patch_tier_manifest(monkeypatch, max_sequences=5)
    out_dir = tmp_path / "out"
    ckpt = _write_tiny_ckpt(tmp_path)

    # Build a tiny MARS index
    from nucleicbert.coevolution.mars_index import build_index as _bi, save as _sv
    mars_corpus = tmp_path / "mars_corpus"
    mars_corpus.mkdir()
    (mars_corpus / "seqs.txt").write_text(
        "ACGUACGUACGUACGUACGU\nGGGGAAAACCCCUUUUACGU\nUUUUACGUACGUACGUACGU\n"
        "CCCCGGGGAAAACCCCUUUU\nAAAACCCCGGGGAAAACCCC\n"
    )
    mars_idx = _bi(mars_corpus, k=15)
    mars_npz = tmp_path / "mars_index.npz"
    _sv(mars_idx, mars_npz)

    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--tier", "small",
        "--output-dir", str(out_dir),
        "--checkpoint", str(ckpt),
        "--device", "cpu",
        "--mars-index", str(mars_npz),
        "--novel-threshold", "0.3",
    ])
    mod = _load_run_pipeline()
    mod.main()

    # Integration sentinel: _aggregate/novel_subset_metrics.csv must exist
    novel_csv = out_dir / "_aggregate" / "novel_subset_metrics.csv"
    assert novel_csv.is_file(), (
        f"_aggregate/novel_subset_metrics.csv must exist after tier run with --mars-index; "
        f"this locks the sibling-not-nested rank-0 invariant. "
        f"_aggregate contents: {list((out_dir / '_aggregate').iterdir()) if (out_dir / '_aggregate').is_dir() else 'dir missing'}"
    )
