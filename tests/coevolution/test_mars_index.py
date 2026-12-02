"""Tests for nucleicbert.coevolution.mars_index."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

# ---- All tests in this file fail at collection if mars_index is absent ----
from nucleicbert.coevolution.mars_index import (
    build_index,
    load,
    query_distance,
    query_distances_batch,
    save,
)
from nucleicbert.coevolution.mars_index import _kmer_set  # private helper used in tests 6+7


# ---------------------------------------------------------------------------
# Helper: build a tiny MARS corpus in tmp_path
# ---------------------------------------------------------------------------

def _make_mars_corpus(tmp_path: Path, sequences: list[str], n_files: int = 1) -> Path:
    """Write sequences across n_files .txt files in tmp_path / 'mars_corpus'.

    Distributes sequences round-robin across files. One sequence per line.
    Returns the corpus directory Path.
    """
    corpus_dir = tmp_path / "mars_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    buckets: list[list[str]] = [[] for _ in range(n_files)]
    for idx, seq in enumerate(sequences):
        buckets[idx % n_files].append(seq)
    for file_idx, bucket in enumerate(buckets):
        fpath = corpus_dir / f"seqs_{file_idx:02d}.txt"
        fpath.write_text("\n".join(bucket) + "\n")
    return corpus_dir


# ---------------------------------------------------------------------------
# Test 1: build_index returns correct dict structure
# ---------------------------------------------------------------------------

def test_build_index_fixture_corpus(tmp_path):
    """build_index returns expected schema on a 5-seq tmp corpus."""
    sequences = [
        "ACGUACGUACGUACGUACGU",          # 20 chars, k=15 -> 6 unique 15-mers
        "GGGGAAAACCCCUUUUACGUACGU",       # 24 chars, k=15 -> 10 unique 15-mers
        "UUUUACGUACGUACGUACGU",           # 20 chars
        "CCCCGGGGAAAACCCCUUUU",           # 20 chars
        "ACGUUUUUUUUUUUUUUUUU",           # 20 chars
    ]
    corpus_dir = _make_mars_corpus(tmp_path, sequences, n_files=3)
    index = build_index(corpus_dir, k=15)

    # Key set is exact
    assert set(index.keys()) == {
        "kmer_keys", "postings_offsets", "postings_seqids",
        "mars_seq_kmer_counts", "_meta",
    }, f"Unexpected index keys: {set(index.keys())}"

    kmer_keys = index["kmer_keys"]
    postings_offsets = index["postings_offsets"]
    postings_seqids = index["postings_seqids"]
    mars_seq_kmer_counts = index["mars_seq_kmer_counts"]

    # kmer_keys: uint64, sorted strictly ascending
    assert kmer_keys.dtype == np.uint64, f"kmer_keys.dtype must be uint64, got {kmer_keys.dtype}"
    assert np.all(np.diff(kmer_keys) > 0), "kmer_keys must be strictly sorted"

    K = kmer_keys.size
    # postings_offsets: int64, shape (K+1,), CSR invariants
    assert postings_offsets.dtype == np.int64, f"postings_offsets.dtype must be int64"
    assert postings_offsets.shape == (K + 1,), (
        f"postings_offsets must have shape ({K+1},), got {postings_offsets.shape}"
    )
    assert postings_offsets[0] == 0, "postings_offsets[0] must be 0"
    assert postings_offsets[-1] == postings_seqids.size, (
        f"postings_offsets[-1] must equal postings_seqids.size ({postings_seqids.size})"
    )

    # postings_seqids: int32
    assert postings_seqids.dtype == np.int32, f"postings_seqids.dtype must be int32"

    # mars_seq_kmer_counts: int32, shape (5,)
    assert mars_seq_kmer_counts.dtype == np.int32, f"mars_seq_kmer_counts.dtype must be int32"
    assert mars_seq_kmer_counts.shape == (5,), (
        f"mars_seq_kmer_counts.shape must be (5,), got {mars_seq_kmer_counts.shape}"
    )

    # _meta: parse to dict (either already dict from build_index, or 0-d array from loaded NPZ)
    raw_meta = index["_meta"]
    if isinstance(raw_meta, dict):
        meta = raw_meta
    else:
        meta_str = raw_meta.item() if hasattr(raw_meta, "item") else str(raw_meta)
        meta = json.loads(meta_str)
    assert meta["schema_version"] == "mars-index/1.1", (
        f"schema_version must be 'mars-index/1.1', got {meta['schema_version']!r}"
    )
    assert meta["k"] == 15, f"_meta.k must be 15, got {meta['k']}"
    assert meta["n_seqs"] == 5, f"_meta.n_seqs must be 5, got {meta['n_seqs']}"


# ---------------------------------------------------------------------------
# Test 2: save / load round-trip
# ---------------------------------------------------------------------------

def test_save_load_roundtrip(tmp_path):
    """save(index, path) then load(path) preserves all arrays and _meta."""
    sequences = [
        "ACGUACGUACGUACGUACGU",
        "GGGGAAAACCCCUUUUACGUACGU",
        "UUUUACGUACGUACGUACGU",
    ]
    corpus_dir = _make_mars_corpus(tmp_path, sequences)
    index = build_index(corpus_dir, k=15)
    npz_path = tmp_path / "mars_index.npz"
    save(index, npz_path)
    loaded = load(npz_path)

    # Array equality
    assert np.array_equal(loaded["kmer_keys"], index["kmer_keys"]), "kmer_keys mismatch"
    assert np.array_equal(loaded["postings_offsets"], index["postings_offsets"]), (
        "postings_offsets mismatch"
    )
    assert np.array_equal(loaded["postings_seqids"], index["postings_seqids"]), (
        "postings_seqids mismatch"
    )
    assert np.array_equal(loaded["mars_seq_kmer_counts"], index["mars_seq_kmer_counts"]), (
        "mars_seq_kmer_counts mismatch"
    )

    # _meta: load() returns a parsed dict; compare by field values
    # loaded["_meta"] is always a dict (load() parses the JSON 0-d array)
    loaded_meta = loaded["_meta"]
    saved_meta_raw = index["_meta"]
    saved_meta = saved_meta_raw if isinstance(saved_meta_raw, dict) else json.loads(
        saved_meta_raw.item() if hasattr(saved_meta_raw, "item") else str(saved_meta_raw)
    )
    for key in ("schema_version", "k", "n_seqs"):
        assert loaded_meta.get(key) == saved_meta.get(key), (
            f"_meta.{key} mismatch after save/load: {loaded_meta.get(key)!r} vs {saved_meta.get(key)!r}"
        )


# ---------------------------------------------------------------------------
# Test 3: query_distance exact match -> 0.0
# ---------------------------------------------------------------------------

def test_query_distance_exact_match(tmp_path):
    """query_distance on a sequence that was indexed returns (0.0, seq_id)."""
    seq = "ACGUACGUACGUACGUACGUACGUACGU"  # 28 chars
    sequences = [seq, "GGGGAAAACCCCUUUUACGUACGU"]
    corpus_dir = _make_mars_corpus(tmp_path, sequences)
    index = build_index(corpus_dir, k=15)
    dist, seq_id = query_distance(index, seq)
    assert dist == 0.0, f"Exact match must return distance 0.0, got {dist}"
    assert seq_id == 0, f"Exact match must return seq_id 0, got {seq_id}"


# ---------------------------------------------------------------------------
# Test 4: query_distance no overlap -> 1.0
# ---------------------------------------------------------------------------

def test_query_distance_no_overlap(tmp_path):
    """query with no shared 15-mers returns distance 1.0."""
    # Corpus seq: all-A (one unique 15-mer hash of AAAAAAAAAAAAAAA)
    sequences = ["AAAAAAAAAAAAAAAAAAAAAAAAA"]  # 25 As
    corpus_dir = _make_mars_corpus(tmp_path, sequences)
    index = build_index(corpus_dir, k=15)

    # Query: all-G (no shared 15-mers with all-A corpus)
    dist, _seq_id = query_distance(index, "GGGGGGGGGGGGGGGGGGGGGGGGGGGG")
    assert dist == 1.0, f"No-overlap query must return distance 1.0, got {dist}"


# ---------------------------------------------------------------------------
# Test 5: query_distance short sequence (< k) -> (1.0, -1)
# ---------------------------------------------------------------------------

def test_query_distance_short_sequence(tmp_path):
    """sequence shorter than k=15 returns (1.0, -1)."""
    sequences = ["ACGUACGUACGUACGUACGU", "GGGGAAAACCCCUUUUACGU"]
    corpus_dir = _make_mars_corpus(tmp_path, sequences)
    index = build_index(corpus_dir, k=15)

    result = query_distance(index, "ACGUACGU")  # 8 chars < k=15
    assert result == (1.0, -1), f"Short sequence must return (1.0, -1), got {result}"


# ---------------------------------------------------------------------------
# Test 6: _kmer_set drops ambiguity codes (N)
# ---------------------------------------------------------------------------

def test_kmer_set_drops_ambiguity(tmp_path):
    """N-containing windows are excluded from _kmer_set."""
    seq_with_n = "ACGUACGUACGUACGU" + "N" + "ACGUACGUACGUACGU"
    # Length 33, N at position 16
    # windows where N is NOT in [i, i+14]: i+14 < 16 (i < 2) OR i > 16
    # i.e. i in {0, 1} OR i in {17, 18} -> 4 valid windows
    hashes_with_n = _kmer_set(seq_with_n, k=15)
    # Compare to the same-length string without N:
    seq_clean = "ACGUACGUACGUACGU" + "A" + "ACGUACGUACGUACGU"  # same but N replaced
    hashes_clean = _kmer_set(seq_clean, k=15)

    # The contaminated windows are excluded, so hashes_with_n is a strict subset of hashes_clean
    assert len(hashes_with_n) > 0, "hashes_with_n must have at least one valid k-mer"
    assert len(hashes_with_n) < len(hashes_clean), (
        f"N-contaminated sequence should yield fewer k-mers than clean: "
        f"{len(hashes_with_n)} vs {len(hashes_clean)}"
    )
    # Valid hashes must be a subset of clean hashes (same windows, same content for valid ones)
    # (this holds because replacing N with A changes the N-contaminated windows only,
    #  but valid windows in both strings are identical in chars)
    assert set(hashes_with_n).issubset(set(hashes_clean)), (
        "valid hashes of N-containing sequence must be a subset of the clean sequence's hashes"
    )


# ---------------------------------------------------------------------------
# Test 7: _kmer_set T->U normalization
# ---------------------------------------------------------------------------

def test_kmer_set_t_to_u_normalisation(tmp_path):
    """T and U are treated identically by _kmer_set."""
    s1 = _kmer_set("ACGTACGTACGTACGT", k=15)  # DNA (T)
    s2 = _kmer_set("ACGUACGUACGUACGU", k=15)  # RNA (U)
    assert np.array_equal(s1, s2), (
        f"T and U must produce identical k-mer hashes; "
        f"s1={s1[:3]}..., s2={s2[:3]}..."
    )


# ---------------------------------------------------------------------------
# Test 8: _meta header is deterministic across two builds
# ---------------------------------------------------------------------------

def test_mars_index_npz_meta_deterministic(tmp_path):
    """saving the same index twice gives byte-identical _meta (excluding timestamp)."""
    sequences = [
        "ACGUACGUACGUACGUACGU",
        "GGGGAAAACCCCUUUUACGUACGU",
        "UUUUACGUACGUACGUACGU",
    ]
    corpus_dir = _make_mars_corpus(tmp_path, sequences)
    index1 = build_index(corpus_dir, k=15)
    index2 = build_index(corpus_dir, k=15)

    npz1 = tmp_path / "idx1.npz"
    npz2 = tmp_path / "idx2.npz"
    save(index1, npz1)
    save(index2, npz2)
    loaded1 = load(npz1)
    loaded2 = load(npz2)

    # load() returns _meta as a parsed dict
    m1 = loaded1["_meta"]
    m2 = loaded2["_meta"]
    if not isinstance(m1, dict):
        m1 = json.loads(m1.item() if hasattr(m1, "item") else str(m1))
    if not isinstance(m2, dict):
        m2 = json.loads(m2.item() if hasattr(m2, "item") else str(m2))

    # Compare all fields EXCEPT build_timestamp (may differ by milliseconds)
    for key in ("schema_version", "k", "n_seqs"):
        assert m1.get(key) == m2.get(key), (
            f"_meta.{key} must be identical across two builds: {m1.get(key)!r} vs {m2.get(key)!r}"
        )

    # Structural arrays must be bit-identical
    assert np.array_equal(loaded1["kmer_keys"], loaded2["kmer_keys"]), (
        "kmer_keys must be bit-identical across two builds from same corpus"
    )
    assert np.array_equal(loaded1["postings_offsets"], loaded2["postings_offsets"]), (
        "postings_offsets must be bit-identical"
    )
    assert np.array_equal(loaded1["postings_seqids"], loaded2["postings_seqids"]), (
        "postings_seqids must be bit-identical"
    )
    assert np.array_equal(loaded1["mars_seq_kmer_counts"], loaded2["mars_seq_kmer_counts"]), (
        "mars_seq_kmer_counts must be bit-identical"
    )


# ---------------------------------------------------------------------------
# Test 9: mars_index module is torch-free (eager tier)
# ---------------------------------------------------------------------------

def test_mars_index_module_is_torch_free(tmp_path):
    """importing nucleicbert.coevolution.mars_index must not pull torch or matplotlib."""
    PROBE_SCRIPT = (
        "import sys; "
        "import nucleicbert.coevolution; "
        "from nucleicbert.coevolution import mars_index; "
        "assert 'torch' not in sys.modules, f'torch leaked: {list(sys.modules.keys())}'; "
        "assert 'matplotlib' not in sys.modules, f'matplotlib leaked: {list(sys.modules.keys())}'; "
        "print('OK')"
    )
    result = subprocess.run(
        [sys.executable, "-c", PROBE_SCRIPT],
        capture_output=True,
        timeout=30,
    )
    assert b"OK" in result.stdout, (
        f"mars_index eager-tier isolation failed. "
        f"stdout={result.stdout!r}, stderr={result.stderr!r}"
    )


# ---------------------------------------------------------------------------
# Test 10: query_distance partial overlap
# ---------------------------------------------------------------------------

def test_query_distance_partial_overlap(tmp_path):
    """Jaccard distance is computed correctly for partial overlap.

    index seq = "ACGUACGUACGUACGUACGU" (20 chars, 20-15+1=6 windows).
    After dedup, unique 15-mer count for this periodic sequence must be computed.
    query = "ACGUACGUACGUACGUACGUGGGG" (24 chars, 24-15+1=10 windows).
    The first 6 windows of query are identical to the 6 windows of the indexed seq.
    Unique 15-mers: query has 10 unique 15-mers (positions 0..9);
    indexed seq has 6 unique 15-mers. The intersection = 6.
    union = 6 + 10 - 6 = 10. Jaccard distance = 1 - 6/10 = 0.4.
    """
    index_seq = "ACGUACGUACGUACGUACGU"   # 20 chars
    query_seq  = "ACGUACGUACGUACGUACGUGGGG"  # 24 chars

    corpus_dir = _make_mars_corpus(tmp_path, [index_seq])
    index = build_index(corpus_dir, k=15)

    dist, _seq_id = query_distance(index, query_seq)

    # Compute expected: _kmer_set gives unique hashes
    index_kmers = _kmer_set(index_seq, k=15)
    query_kmers  = _kmer_set(query_seq, k=15)
    intersection = len(set(index_kmers).intersection(set(query_kmers)))
    union = len(set(index_kmers).union(set(query_kmers)))
    expected = 1.0 - intersection / union if union > 0 else 1.0

    assert dist == pytest.approx(expected, abs=1e-6), (
        f"Partial-overlap Jaccard distance must be ~{expected:.4f}, got {dist}"
    )
