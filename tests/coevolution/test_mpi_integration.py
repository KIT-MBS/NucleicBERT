"""Real mpiexec-gated integration tests for MPI dispatch.

These tests exercise the end-to-end subprocess + mpiexec path. They skip
cleanly when either ``mpiexec`` or ``mpi4py`` is unavailable (double gate).

Tests:
  (1) test_mpi_family_dispatch_matches_single_rank — mpiexec -n 2 vs plain
      python on the 2-family fixture; asserts np.array_equal MI
      (bit-equal under OMP_NUM_THREADS=1) and
      np.allclose(rtol=1e-7, atol=1e-12) DCA across per-family baselines.npz.
  (2) test_rank0_only_download — mpiexec -n 2 with --skip-download +
      pre-populated fixtures (no urlopen-mock across
      subprocess boundary); asserts exit 0 + every family output dir exists.
  (3) test_mpi_empty_rank_no_deadlock — mpiexec -n 4
      on the 2-family fixture; 2 ranks get empty slices. The pipeline's
      ``gather([], root=0)`` must keep them in the collective.
  (4) test_mpi_abort_on_peer_failure — NB_RANK_CRASH_SENTINEL=1 makes rank 1
      raise RuntimeError; mpiexec returncode must be non-zero (OpenMPI aborts the job when a peer exits non-zero).
  (5) test_mpi_misconfig_crashes — OMPI_COMM_WORLD_SIZE=4 injected
      into a 2-rank launch; check_mpi_consistency() raises RuntimeError
      naming both counts; mpiexec returncode is non-zero.

Design notes:
  - (3) is an empty-rank deadlock regression gate.
  - Subprocess-visible env-var injection via NB_TIER_MANIFEST_OVERRIDE
    (on ``download.load_tier_manifest``) and NB_CONFIG_OVERRIDE (on
    ``scripts/run_pipeline.py`` Stage-0 model build); NO in-process
    urlopen-mock helper or patched TIER_MANIFESTS — monkeypatches do
    not cross subprocess boundaries.
  - Multi-family manifest at
    ``tests/coevolution/data/multi_family_manifest.json``.
  - Gate on BOTH ``shutil.which('mpiexec')`` AND
    ``importlib.util.find_spec('mpi4py')``.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


MPIEXEC = shutil.which("mpiexec")
HAS_MPI4PY = importlib.util.find_spec("mpi4py") is not None

# Double gate -- both mpiexec AND mpi4py required.
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available"),
    pytest.mark.skipif(not HAS_MPI4PY, reason="mpi4py not installed"),
]


REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_PIPELINE = REPO_ROOT / "scripts" / "run_pipeline.py"
MULTI_FAMILY_MANIFEST = (
    Path(__file__).resolve().parent / "data" / "multi_family_manifest.json"
)
PY = sys.executable


# Tiny BERT config shared by every subprocess invocation in this module —
# matches tests/test_run_pipeline.py::_TINY_CONFIG (max_length=128 so tiny
# 9-column MSAs fit trivially; 32 hidden / 2 layers / 2 heads keeps
# Stage-0 model load under ~1 s per rank). The subprocess reads this from
# disk via the NB_CONFIG_OVERRIDE env var.
_TINY_CONFIG = {
    "vocab_size": 25,
    "hidden_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "dropout": 0.1,
    "max_length": 128,
    "position_embedding": "learned",
}


# ---------------------------------------------------------------------------
# Subprocess-friendly helpers
# ---------------------------------------------------------------------------
def _build_and_save_tiny_ckpt(tmp_path: Path) -> tuple[Path, Path]:
    """Build a tiny BERT matching ``_TINY_CONFIG`` and save its Lightning-shaped ckpt.

    Returns ``(ckpt_path, nb_config_path)``. The ``nb_config_path`` is a
    JSON dump of ``_TINY_CONFIG`` consumable by the subprocess via
    ``NB_CONFIG_OVERRIDE`` — subprocess cannot monkeypatch
    ``nucleicbert.models.bert.NB_CONFIG`` across the mpiexec boundary.

    State dict keys are prefixed with ``model.`` to match Lightning's
    wrapping — ``scripts/run_pipeline.py::_run_analysis_phase`` invokes
    ``load_state_dict_from_checkpoint`` which strips the prefix.
    """
    import torch  # function-local — keeps test-module import cheap
    from nucleicbert.models.bert import BERT

    bert = BERT(**_TINY_CONFIG).eval()
    ckpt = tmp_path / "tiny_bert_ckpt.pt"
    torch.save(
        {"state_dict": {f"model.{k}": v for k, v in bert.state_dict().items()}},
        ckpt,
    )
    cfg_path = tmp_path / "tiny_nb_config.json"
    cfg_path.write_text(json.dumps(_TINY_CONFIG))
    return ckpt, cfg_path


def _prepopulate_family(out_dir: Path, accession: str) -> Path:
    """Write the ``alignment.filtered.fasta`` + ``metadata.json`` pair that
    ``--skip-download`` + Stage-2 analyze_family require, for one family.

    Fixture contents — enough real content for MSABaselines to compute a
    real MI matrix + pseudo-DCA matrix:
      * 8 sequences (exceeds MSABaselines's min-N requirement)
      * 9 aligned columns (> 2 so pairwise stats are defined)
      * Some per-column variation so MI/DCA are not all-zero
      * NO contacts.tsv — analyze_family handles its absence gracefully
        (contacts_path=None path inside _run_analysis_phase).

    Writes into ``out_dir / accession /``. Idempotent — safe to call
    multiple times with overlapping targets.
    """
    fam_dir = out_dir / accession
    fam_dir.mkdir(parents=True, exist_ok=True)
    fasta_lines = [
        ">seq0", "ACGUAACGU",
        ">seq1", "ACGUAACGG",
        ">seq2", "ACGUCACGU",
        ">seq3", "ACGGAACGU",
        ">seq4", "ACGUAACGU",
        ">seq5", "ACGUAACGG",
        ">seq6", "AUGUAACGU",
        ">seq7", "ACGUAACCU",
    ]
    (fam_dir / "alignment.filtered.fasta").write_text("\n".join(fasta_lines) + "\n")
    meta = {
        "accession": accession,
        "n_seqs_raw": 8,
        "n_seqs_filtered": 8,
        "msa_length": 9,
        "gap_cols_removed": 0,
        "m_eff": 6.0,
        "filters": {"min_seqs": 1, "max_gap_frac": 1.0, "max_sequences": 100},
    }
    (fam_dir / "metadata.json").write_text(json.dumps(meta))
    return fam_dir


def _build_env(
    manifest_path: Path,
    nb_config_path: Path,
    *,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build the subprocess env with the test-hook env vars.

    * ``NB_TIER_MANIFEST_OVERRIDE`` — subprocess-visible
      manifest injection.
    * ``NB_CONFIG_OVERRIDE`` — subprocess-visible NB_CONFIG override so
      Stage 0 loads a tiny BERT rather than the 1024-hidden default.
    * ``OMP_NUM_THREADS=1`` — pins BLAS threads for
      bit-equal determinism across rank counts.
    """
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "NB_TIER_MANIFEST_OVERRIDE": str(manifest_path),
        "NB_CONFIG_OVERRIDE": str(nb_config_path),
    }
    if extra is not None:
        env.update(extra)
    return env


# ---------------------------------------------------------------------------
# (1) Multi-rank dispatch determinism
# ---------------------------------------------------------------------------
def test_mpi_family_dispatch_matches_single_rank(tmp_path):
    """mpiexec -n 2 matches plain python byte-for-byte.

    Pre-populates the 2 families from the multi-family fixture into both
    output directories, points ``NB_TIER_MANIFEST_OVERRIDE`` at the fixture,
    then compares per-family ``baselines.npz`` between the single-rank and
    2-rank runs — MI via ``np.array_equal`` (bit-equal under
    OMP_NUM_THREADS=1; einsum-only), DCA via
    ``np.allclose(rtol=1e-7, atol=1e-12)`` (``np.linalg.inv`` has bounded
    drift).
    """
    ckpt, nb_config = _build_and_save_tiny_ckpt(tmp_path)
    ref = tmp_path / "ref"
    mpi = tmp_path / "mpi"
    for entry in json.loads(MULTI_FAMILY_MANIFEST.read_text()):
        _prepopulate_family(ref, entry["accession"])
        _prepopulate_family(mpi, entry["accession"])

    env = _build_env(MULTI_FAMILY_MANIFEST, nb_config)

    # Reference: plain python, size==1.
    subprocess.run(
        [PY, str(RUN_PIPELINE),
         "--tier", "small", "--skip-download",
         "--checkpoint", str(ckpt), "--output-dir", str(ref),
         "--device", "cpu"],
        env=env, check=True, timeout=240,
    )
    # MPI: 2 ranks — one family per rank under the round-robin scatter.
    subprocess.run(
        [MPIEXEC, "-n", "2", PY, str(RUN_PIPELINE),
         "--tier", "small", "--skip-download",
         "--checkpoint", str(ckpt), "--output-dir", str(mpi),
         "--device", "cpu"],
        env=env, check=True, timeout=240,
    )

    # Baseline cache path (default layout: {output_dir}/{accession}/baselines.npz).
    for entry in json.loads(MULTI_FAMILY_MANIFEST.read_text()):
        acc = entry["accession"]
        ref_npz = ref / acc / "baselines.npz"
        mpi_npz = mpi / acc / "baselines.npz"
        assert ref_npz.exists(), (
            f"single-rank run missing {ref_npz}; dir contents: "
            f"{list((ref / acc).iterdir())}"
        )
        assert mpi_npz.exists(), (
            f"mpi run missing {mpi_npz}; dir contents: "
            f"{list((mpi / acc).iterdir())}"
        )
        with np.load(ref_npz) as r, np.load(mpi_npz) as m:
            # MI is einsum-only, bit-equal across
            # thread counts. Under OMP_NUM_THREADS=1 we demand np.array_equal.
            assert np.array_equal(r["mi_matrix"], m["mi_matrix"]), (
                f"MI drift across rank counts for {acc}"
            )
            # DCA acknowledges np.linalg.inv non-associative reduction drift.
            assert np.allclose(
                r["dca_matrix"], m["dca_matrix"], rtol=1e-7, atol=1e-12,
            ), f"DCA drift across rank counts for {acc}"


# ---------------------------------------------------------------------------
# (2) Rank-0 download guard — subprocess-safe via --skip-download
# ---------------------------------------------------------------------------
def test_rank0_only_download(tmp_path):
    """Use --skip-download + pre-populated fixtures rather
    than urlopen monkeypatch which does not cross mpiexec subprocess.

    With --skip-download, ``_run_download_phase`` is never invoked; the
    rank-0 guard on _run_download_phase is therefore trivially
    honoured. The real assertion here is that mpiexec -n 2 + analyze_family
    on both families completes successfully AND produces per-family outputs
    — i.e. the rank-0-only download phase is properly bypassed and Stage 2
    still runs on every non-empty rank.
    """
    ckpt, nb_config = _build_and_save_tiny_ckpt(tmp_path)
    out = tmp_path / "mpi"
    for entry in json.loads(MULTI_FAMILY_MANIFEST.read_text()):
        _prepopulate_family(out, entry["accession"])

    env = _build_env(MULTI_FAMILY_MANIFEST, nb_config)

    r = subprocess.run(
        [MPIEXEC, "-n", "2", PY, str(RUN_PIPELINE),
         "--tier", "small", "--skip-download",
         "--checkpoint", str(ckpt), "--output-dir", str(out),
         "--device", "cpu"],
        env=env, capture_output=True, timeout=240,
    )
    assert r.returncode == 0, (
        f"rank-0 download path failed: returncode={r.returncode}\n"
        f"stdout={r.stdout!r}\nstderr={r.stderr!r}"
    )
    # Every family contributed — round-robin scatter on 2 ranks x 2 families
    # means each rank analyzes one family. Both family output dirs must
    # contain the baselines.npz + visualization_summary.json artifacts.
    for entry in json.loads(MULTI_FAMILY_MANIFEST.read_text()):
        fam_dir = out / entry["accession"]
        assert fam_dir.exists(), (
            f"{entry['accession']} output dir missing after -n 2 run"
        )
        assert (fam_dir / "visualization_summary.json").exists(), (
            f"Stage 2 output missing for {entry['accession']}"
        )


# ---------------------------------------------------------------------------
# (3) Empty-rank no-deadlock — regression gate
# ---------------------------------------------------------------------------
def test_mpi_empty_rank_no_deadlock(tmp_path):
    """4 ranks x 2 families -> 2 empty ranks must not deadlock.

    The pipeline's ``if not my_entries: barrier() -> gather([], root=0)``
    keeps empty ranks in every collective. Without it, ranks 2 & 3 would
    return early and ranks 0 & 1 would hang at ``MPI.COMM_WORLD.gather``
    forever.
    """
    ckpt, nb_config = _build_and_save_tiny_ckpt(tmp_path)
    out = tmp_path / "mpi4"
    for entry in json.loads(MULTI_FAMILY_MANIFEST.read_text()):
        _prepopulate_family(out, entry["accession"])

    env = _build_env(MULTI_FAMILY_MANIFEST, nb_config)

    r = subprocess.run(
        [MPIEXEC, "-n", "4", PY, str(RUN_PIPELINE),
         "--tier", "small", "--skip-download",
         "--checkpoint", str(ckpt), "--output-dir", str(out),
         "--device", "cpu"],
        env=env, capture_output=True, timeout=180,
    )
    assert r.returncode == 0, (
        f"Empty ranks deadlocked or errored. returncode={r.returncode}\n"
        f"stdout={r.stdout!r}\nstderr={r.stderr!r}"
    )


# ---------------------------------------------------------------------------
# (4) Rank-abort propagation (NB_RANK_CRASH_SENTINEL)
# ---------------------------------------------------------------------------
def test_mpi_abort_on_peer_failure(tmp_path):
    """NB_RANK_CRASH_SENTINEL=1 makes rank 1 raise; mpiexec returncode != 0.

    OpenMPI default behaviour: when a rank exits with a non-zero status
    (here, an uncaught RuntimeError propagates through Python to exit code
    1), ``mpiexec`` aborts the whole job and surfaces a non-zero returncode
    to the caller. Proves the rank-failure path does NOT silently deadlock
    on the other ranks' collectives.
    """
    ckpt, nb_config = _build_and_save_tiny_ckpt(tmp_path)
    out = tmp_path / "abort"
    for entry in json.loads(MULTI_FAMILY_MANIFEST.read_text()):
        _prepopulate_family(out, entry["accession"])

    env = _build_env(
        MULTI_FAMILY_MANIFEST, nb_config,
        extra={"NB_RANK_CRASH_SENTINEL": "1"},
    )
    r = subprocess.run(
        [MPIEXEC, "-n", "2", PY, str(RUN_PIPELINE),
         "--tier", "small", "--skip-download",
         "--checkpoint", str(ckpt), "--output-dir", str(out),
         "--device", "cpu"],
        env=env, capture_output=True, timeout=120,
    )
    assert r.returncode != 0, (
        f"Expected non-zero returncode on rank-1 crash; got {r.returncode}\n"
        f"stdout={r.stdout!r}\nstderr={r.stderr!r}"
    )


# ---------------------------------------------------------------------------
# (5) MPI misconfig crash — launcher size disagreement
# ---------------------------------------------------------------------------
def test_mpi_misconfig_crashes(tmp_path):
    """launcher env var disagrees with COMM_WORLD.Get_size() -> RuntimeError.

    Deliberately injects ``OMPI_COMM_WORLD_SIZE=4`` into the child process
    env AFTER mpiexec wires up the real value. mpiexec always overwrites
    OMPI_COMM_WORLD_SIZE to the real launched size, so the parent env
    version is ignored — we use a ``env OMPI_COMM_WORLD_SIZE=4`` prefix as
    the child command to re-override in the child.
    ``check_mpi_consistency()`` reads the launcher hint first
    (``_LAUNCHER_SIZE_ENV_KEYS`` starts with OMPI_COMM_WORLD_SIZE) and
    compares to the real world size, raising RuntimeError naming both
    values. Subprocess returncode must be non-zero and stderr must mention
    both "4" and "2".
    """
    ckpt, nb_config = _build_and_save_tiny_ckpt(tmp_path)
    out = tmp_path / "misconfig"
    for entry in json.loads(MULTI_FAMILY_MANIFEST.read_text()):
        _prepopulate_family(out, entry["accession"])

    env = _build_env(MULTI_FAMILY_MANIFEST, nb_config)
    # ``env OMPI_COMM_WORLD_SIZE=4 ...`` reassigns the env var in the child
    # AFTER mpiexec sets it to 2. This ensures the launcher_size
    # discriminator sees 4 while COMM_WORLD.Get_size() actually reports 2,
    # firing the check_mpi_consistency() RuntimeError.
    r = subprocess.run(
        [MPIEXEC, "-n", "2", "env", "OMPI_COMM_WORLD_SIZE=4",
         PY, str(RUN_PIPELINE),
         "--tier", "small", "--skip-download",
         "--checkpoint", str(ckpt), "--output-dir", str(out),
         "--device", "cpu"],
        env=env, capture_output=True, timeout=120,
    )
    assert r.returncode != 0, (
        f"Expected non-zero returncode on MPI size mismatch; got {r.returncode}\n"
        f"stdout={r.stdout!r}\nstderr={r.stderr!r}"
    )
    combined = (r.stdout + r.stderr).decode(errors="replace")
    # check_mpi_consistency() error message names both counts.
    assert "4" in combined and "2" in combined, (
        f"MPI misconfig stderr must name both sizes (got 4, want 2); "
        f"stdout={r.stdout!r}\nstderr={r.stderr!r}"
    )
