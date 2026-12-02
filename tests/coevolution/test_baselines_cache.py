"""Tests for nucleicbert.coevolution.baselines_cache.

Properties under test:
  - cache stores intermediate tier tensors AND final MI/DCA matrices
  - cache key = SHA-256 of FASTA bytes + all MSABaselines kwargs + schema_version
  - one .npz file, _meta is 0-d JSON-encoded array header
  - strict content-hash match -> ValueError on any mismatch, naming both values
  - schema_version constant "baselines-cache/1.0"
  - .tmp.npz cleanup on BaseException (incl. KeyboardInterrupt, SystemExit)
  - round-trip, schema drift, kwarg drift, force-recompute, no-cache tests
  - BaseException wrapper must cover the WHOLE save sequence
    (savez_compressed failure, integrity check failure), not just Path.replace.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _write_fasta(path: Path, seqs: list[str]) -> None:
    """Write an aligned FASTA (all seqs must be equal length)."""
    with path.open("w") as f:
        for i, s in enumerate(seqs):
            f.write(f">seq{i}\n{s}\n")


def _canonical_header(
    fasta_bytes: bytes,
    *,
    pseudocount: float = 0.5,
    gap_strategy: str = "fifth_state",
    reweight_threshold: float = 0.8,
    gap_filter_threshold: float = 0.5,
    schema_version: str = "baselines-cache/1.0",
) -> dict:
    """Build a header dict matching the cache header schema.

    The implementation module exposes compute_key(); this helper mirrors
    its return shape so the ValueError-round-trip tests can construct
    explicit mismatched headers without depending on compute_key itself.
    """
    return {
        "schema_version": schema_version,
        "fasta_sha256": hashlib.sha256(fasta_bytes).hexdigest(),
        "pseudocount": float(pseudocount),
        "gap_strategy": gap_strategy,
        "reweight_threshold": float(reweight_threshold),
        "gap_filter_threshold": float(gap_filter_threshold),
    }


def _full_tensor_bundle(L: int = 6, N: int = 4) -> dict[str, np.ndarray]:
    """Return the 11 named tensors written by the baselines cache.

    Names mirror MSABaselines internal attribute names plus the final
    matrices. The schema must preserve ``_N``. Dtypes deliberately heterogeneous so the
    round-trip test exercises preservation.
    """
    A = 5  # ALPHABET_SIZE from msa_baselines
    rng = np.random.default_rng(0)
    return {
        "_weights": rng.random(N, dtype=np.float64),
        "_f_i": rng.random((L, A), dtype=np.float64),
        "_f_ij": rng.random((L, L, A, A), dtype=np.float64),
        "_M_eff": np.asarray(float(N), dtype=np.float64),
        "_keep_columns": np.ones(L, dtype=bool),
        "_msa": rng.integers(0, A, size=(N, L), dtype=np.int8),
        "_L": np.asarray(L, dtype=np.int64),
        "_orig_L": np.asarray(L, dtype=np.int64),
        "_N": np.asarray(N, dtype=np.int64),
        "mi_matrix": rng.random((L, L), dtype=np.float32).astype(np.float32),
        "dca_matrix": rng.random((L, L), dtype=np.float32).astype(np.float32),
    }


# ---------------------------------------------------------------------------
# 1. Schema / key tests
# ---------------------------------------------------------------------------
def test_cache_schema_version_constant():
    """SCHEMA_VERSION is the exact literal "baselines-cache/1.0"."""
    from nucleicbert.coevolution import baselines_cache as bc
    assert bc.SCHEMA_VERSION == "baselines-cache/1.0"


def test_cache_key_content_hash(tmp_path):
    """compute_key hashes the FASTA BYTES, not path/mtime. Includes all kwargs."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG", "ACGA", "ACGC"])
    header = bc.compute_key(
        fasta,
        pseudocount=0.5,
        gap_strategy="fifth_state",
        reweight_threshold=0.8,
        gap_filter_threshold=0.5,
    )
    # Content-hash, not path-hash.
    assert header["fasta_sha256"] == hashlib.sha256(fasta.read_bytes()).hexdigest()
    # Path and mtime explicitly NOT present.
    assert "path" not in header
    assert "mtime" not in header
    # All kwargs carried verbatim.
    assert header["pseudocount"] == 0.5
    assert header["gap_strategy"] == "fifth_state"
    assert header["reweight_threshold"] == 0.8
    assert header["gap_filter_threshold"] == 0.5
    # Schema version carried.
    assert header["schema_version"] == "baselines-cache/1.0"


# ---------------------------------------------------------------------------
# 2. Round-trip
# ---------------------------------------------------------------------------
def test_cache_round_trip(tmp_path):
    """save/load preserves all 11 tensors exactly."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGUAC", "ACGGAC", "ACGAAC", "ACGCAC"])
    cache = tmp_path / "baselines.npz"
    arrays = _full_tensor_bundle(L=6, N=4)
    header = bc.compute_key(
        fasta,
        pseudocount=0.5,
        gap_strategy="fifth_state",
        reweight_threshold=0.8,
        gap_filter_threshold=0.5,
    )
    bc.save(cache, arrays, header)
    assert cache.exists()
    loaded = bc.load(cache, expected_header=header)
    assert loaded is not None
    # All 11 named tensors round-trip (including _N).
    for key in arrays:
        assert key in loaded, f"cache missing key {key!r}"
        assert np.array_equal(loaded[key], arrays[key]), f"tensor drift for {key!r}"


def test_cache_load_missing_returns_none(tmp_path):
    """Absent cache file returns None (not raise) so callers fall back to compute."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    header = bc.compute_key(
        fasta,
        pseudocount=0.5,
        gap_strategy="fifth_state",
        reweight_threshold=0.8,
        gap_filter_threshold=0.5,
    )
    missing = tmp_path / "nope.npz"
    assert bc.load(missing, expected_header=header) is None


def test_cache_load_no_meta_raises(tmp_path):
    """Cache .npz without _meta header -> ValueError containing "no _meta header"."""
    from nucleicbert.coevolution import baselines_cache as bc
    cache = tmp_path / "bad.npz"
    np.savez(cache, _weights=np.zeros(3))  # deliberately no _meta
    header = _canonical_header(b"")  # any header will do
    with pytest.raises(ValueError, match="no _meta header"):
        bc.load(cache, expected_header=header)


# ---------------------------------------------------------------------------
# 3. Mismatch tests (strict content-hash match -> crash loudly)
# ---------------------------------------------------------------------------
def test_cache_mismatch_pseudocount_raises(tmp_path):
    """pseudocount drift -> ValueError naming both old and new values."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    cache = tmp_path / "c.npz"
    arrays = _full_tensor_bundle(L=4, N=2)
    header_saved = bc.compute_key(
        fasta,
        pseudocount=0.5,
        gap_strategy="fifth_state",
        reweight_threshold=0.8,
        gap_filter_threshold=0.5,
    )
    bc.save(cache, arrays, header_saved)
    header_requested = bc.compute_key(
        fasta,
        pseudocount=0.7,
        gap_strategy="fifth_state",
        reweight_threshold=0.8,
        gap_filter_threshold=0.5,
    )
    with pytest.raises(ValueError, match=r"0\.5.*0\.7"):
        bc.load(cache, expected_header=header_requested)


def test_cache_mismatch_schema_version_raises(tmp_path):
    """older cached schema_version -> ValueError naming both versions."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    cache = tmp_path / "c.npz"
    arrays = _full_tensor_bundle(L=4, N=2)
    # Manually write a cache with a stale schema version.
    stale_header = _canonical_header(
        fasta.read_bytes(), schema_version="baselines-cache/0.9",
    )
    bc.save(cache, arrays, stale_header)
    current_header = _canonical_header(fasta.read_bytes())  # schema 1.0
    with pytest.raises(ValueError, match=r"baselines-cache/0\.9.*baselines-cache/1\.0"):
        bc.load(cache, expected_header=current_header)


def test_cache_mismatch_fasta_hash_raises(tmp_path):
    """content-hash drift -> ValueError naming both SHA-256 hexes."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta_a = tmp_path / "a.fa"
    fasta_b = tmp_path / "b.fa"
    _write_fasta(fasta_a, ["ACGU", "ACGG"])
    _write_fasta(fasta_b, ["UCGA", "UCGC"])
    cache = tmp_path / "c.npz"
    arrays = _full_tensor_bundle(L=4, N=2)
    header_a = bc.compute_key(
        fasta_a,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.5,
    )
    bc.save(cache, arrays, header_a)
    header_b = bc.compute_key(
        fasta_b,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.5,
    )
    hash_a = header_a["fasta_sha256"]
    hash_b = header_b["fasta_sha256"]
    with pytest.raises(ValueError, match=f"{hash_a[:8]}.*{hash_b[:8]}"):
        bc.load(cache, expected_header=header_b)


def test_cache_mismatch_gap_strategy_raises(tmp_path):
    """gap_strategy drift -> ValueError naming both strategies."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    cache = tmp_path / "c.npz"
    arrays = _full_tensor_bundle(L=4, N=2)
    header_saved = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.5,
    )
    bc.save(cache, arrays, header_saved)
    header_requested = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="filter",
        reweight_threshold=0.8, gap_filter_threshold=0.5,
    )
    with pytest.raises(ValueError, match=r"fifth_state.*filter"):
        bc.load(cache, expected_header=header_requested)


def test_cache_mismatch_reweight_threshold_raises(tmp_path):
    """reweight_threshold drift -> ValueError naming both thresholds."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    cache = tmp_path / "c.npz"
    arrays = _full_tensor_bundle(L=4, N=2)
    header_saved = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.5,
    )
    bc.save(cache, arrays, header_saved)
    header_requested = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.9, gap_filter_threshold=0.5,
    )
    with pytest.raises(ValueError, match=r"0\.8.*0\.9"):
        bc.load(cache, expected_header=header_requested)


def test_cache_mismatch_gap_filter_threshold_raises(tmp_path):
    """gap_filter_threshold drift -> ValueError naming both values."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    cache = tmp_path / "c.npz"
    arrays = _full_tensor_bundle(L=4, N=2)
    header_saved = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.3,
    )
    bc.save(cache, arrays, header_saved)
    header_requested = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.7,
    )
    with pytest.raises(ValueError, match=r"0\.3.*0\.7"):
        bc.load(cache, expected_header=header_requested)


# ---------------------------------------------------------------------------
# 4. Atomic-write invariants
# ---------------------------------------------------------------------------
def test_atomic_write_no_orphan_tmp(tmp_path):
    """after successful save, no ``*.tmp.npz`` remains in the target dir."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    cache = tmp_path / "baselines.npz"
    header = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.5,
    )
    arrays = _full_tensor_bundle(L=4, N=2)
    bc.save(cache, arrays, header)
    assert cache.exists()
    assert list(cache.parent.glob("*.tmp.npz")) == []


def test_tmp_cleaned_on_interrupt_during_replace(tmp_path, monkeypatch):
    """KeyboardInterrupt during Path.replace cleans .tmp.npz AND re-raises."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    cache = tmp_path / "baselines.npz"
    header = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.5,
    )
    arrays = _full_tensor_bundle(L=4, N=2)

    orig_replace = Path.replace

    def _boom(self, target):
        raise KeyboardInterrupt("simulated ^C during atomic replace")

    monkeypatch.setattr(Path, "replace", _boom)
    with pytest.raises(KeyboardInterrupt):
        bc.save(cache, arrays, header)
    # Both final target and .tmp.npz must be absent.
    assert not cache.exists()
    assert list(cache.parent.glob("*.tmp.npz")) == []


def test_tmp_cleaned_on_exception_during_replace(tmp_path, monkeypatch):
    """RuntimeError during Path.replace cleans .tmp.npz AND re-raises."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    cache = tmp_path / "baselines.npz"
    header = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.5,
    )
    arrays = _full_tensor_bundle(L=4, N=2)

    def _boom(self, target):
        raise RuntimeError("fs full")

    monkeypatch.setattr(Path, "replace", _boom)
    with pytest.raises(RuntimeError, match="fs full"):
        bc.save(cache, arrays, header)
    assert not cache.exists()
    assert list(cache.parent.glob("*.tmp.npz")) == []


def test_tmp_cleaned_on_savez_failure(tmp_path, monkeypatch):
    """savez_compressed failure cleans .tmp.npz.

    If the BaseException wrapper ONLY covered ``.replace``, a mid-savez
    IOError (disk full, etc.) would leak the partial .tmp.npz. The wrapper
    must cover the whole sequence: write, integrity check, and replace.
    """
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    cache = tmp_path / "baselines.npz"

    def _boom(file, **arrays):
        # Simulate a partial write then fail.
        Path(str(file)).write_bytes(b"partial")
        raise IOError("disk full")

    monkeypatch.setattr(np, "savez_compressed", _boom)
    header = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.5,
    )
    arrays = {"_weights": np.zeros(3)}
    with pytest.raises(IOError, match="disk full"):
        bc.save(cache, arrays, header)
    assert not cache.exists()
    assert list(cache.parent.glob("*.tmp.npz")) == [], (
        "whole-sequence BaseException wrapper must "
        "clean .tmp.npz if savez_compressed fails"
    )


def test_tmp_cleaned_on_integrity_check_failure(tmp_path, monkeypatch):
    """Integrity check (zero-byte) raises, .tmp.npz cleaned up."""
    from nucleicbert.coevolution import baselines_cache as bc
    fasta = tmp_path / "msa.fa"
    _write_fasta(fasta, ["ACGU", "ACGG"])
    cache = tmp_path / "baselines.npz"

    def _zero_byte(file, **arrays):
        Path(str(file)).write_bytes(b"")  # zero-byte file -> integrity failure

    monkeypatch.setattr(np, "savez_compressed", _zero_byte)
    header = bc.compute_key(
        fasta,
        pseudocount=0.5, gap_strategy="fifth_state",
        reweight_threshold=0.8, gap_filter_threshold=0.5,
    )
    arrays = {"_weights": np.zeros(3)}
    with pytest.raises(RuntimeError, match="integrity"):
        bc.save(cache, arrays, header)
    assert not cache.exists()
    assert list(cache.parent.glob("*.tmp.npz")) == []


# ---------------------------------------------------------------------------
# 5. _meta 0-d JSON header round-trip
# ---------------------------------------------------------------------------
def test_meta_roundtrip_json_0d_array(tmp_path):
    """_meta is a 0-d numpy array wrapping a JSON-encoded header string.

    Direct np.load round-trip — exercises the serialization format without
    depending on baselines_cache.save()/load() themselves.
    """
    cache = tmp_path / "probe.npz"
    header = {
        "schema_version": "baselines-cache/1.0",
        "fasta_sha256": "deadbeef" * 8,
        "pseudocount": 0.5,
        "gap_strategy": "fifth_state",
        "reweight_threshold": 0.8,
        "gap_filter_threshold": 0.5,
    }
    meta = np.array(json.dumps(header))  # 0-d array of str
    np.savez_compressed(cache, _meta=meta, _weights=np.zeros(3))
    with np.load(cache) as z:
        recovered = json.loads(str(z["_meta"]))
    assert recovered == header
