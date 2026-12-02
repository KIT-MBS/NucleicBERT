"""k-mer Jaccard inverted-index for MARS training-similarity analysis.

Stdlib + numpy only — no torch / matplotlib leak (torch-free import tier).

Public API:
    build_index  — Build a k-mer Jaccard inverted index from a MARS-style corpus
                   (directory of *.txt files, one sequence per line).
    save         — Atomic NPZ save mirroring baselines_cache.save byte-shape verbatim.
    load         — Load NPZ; reconstructs index dict with arrays + parsed _meta dict.
    query_distance      — Return (jaccard_distance, nearest_seq_id).
    query_distances_batch — Vectorise query_distance over a list of sequences.

Internal helpers (importable for tests):
    _normalize  — Degap, uppercase, T->U; returns bytes for byte-level slicing.
    _kmer_set   — Sorted unique uint64 codes of all valid ambiguity-free k-mers.

Hashing (schema "mars-index/1.1"): k-mers are encoded as a 2-bit packing of
the {A=0, C=1, G=2, U=3} alphabet (collision-free for k <= 32). The resulting
uint64 codes are interchangeable with hash values for set-intersection
purposes; this replaces the 1.0 blake2b path for ~100x build-time speedup.
Old "mars-index/1.0" indices are NOT cross-compatible and load() rejects them.

NPZ on-disk schema:
    kmer_keys:             uint64[K]              sorted unique k-mer codes
    postings_offsets:      int64[K+1]             CSR-style boundaries
    postings_seqids:       int32[N_total_postings] per-kmer sorted seq_id arrays
    mars_seq_kmer_counts:  int32[N_seqs]          |M_i| per MARS sequence
    _meta: 0-d <U... numpy string array containing json.dumps(header, sort_keys=True)

Build memory note:
    Per-sequence k-mer arrays are concatenated once at end of Pass 1 so the
    peak overhead is ~O(N_seqs * avg_kmers_per_seq * 12 bytes) (uint64 codes +
    int32 seq_ids), avoiding the per-int Python-object overhead of the 1.0
    path. The 22M-seq corpus still requires ~150-200 GB RAM at build; use
    max_sequences for CI / dev iteration, or run on a fat-memory sbatch.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = (
    "build_index",
    "save",
    "load",
    "query_distance",
    "query_distances_batch",
    "SCHEMA_VERSION",
    "DEFAULT_K",
)

SCHEMA_VERSION = "mars-index/1.1"
DEFAULT_K = 15

# 2-bit base-code lookup table indexed by ASCII byte value.
# Valid bases A/C/G/U map to 0/1/2/3; everything else (N, Y, W, gaps, ...) maps
# to 255. A k-mer window is "valid" iff all k bytes resolve to < 4. With k <= 32
# the packed k-mer fits in uint64 (2 bits per base), so this packing is itself
# the hash — no blake2b needed, no collisions.
_LOOKUP = np.full(256, 255, dtype=np.uint8)
_LOOKUP[ord("A")] = 0
_LOOKUP[ord("C")] = 1
_LOOKUP[ord("G")] = 2
_LOOKUP[ord("U")] = 3


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _normalize(seq: str) -> bytes:
    """Degap, uppercase, T->U; returns bytes for byte-level slicing.

    Transformations applied in order:
        1. uppercase
        2. strip gaps: '-' and '.'
        3. T -> U  (RNA normalisation)
        4. encode to ASCII bytes
    """
    return seq.upper().replace("-", "").replace(".", "").replace("T", "U").encode("ascii")


def _kmer_set(seq: str, k: int = DEFAULT_K) -> np.ndarray:
    """Return sorted unique uint64 codes of all valid ambiguity-free k-mers.

    Vectorised 2-bit packing: each base maps to 2 bits (A=0, C=1, G=2, U=3),
    so a k-mer of length k packs into 2k bits. Stored as uint64; collision-free
    for k <= 32. Windows containing any non-{A,C,G,U} byte are dropped.

    Args:
        seq: RNA (or DNA) sequence string. May contain gaps, lowercase, T residues.
        k:   k-mer length. Default 15 (4^15 collision floor). Must be <= 32.

    Returns:
        np.ndarray of dtype uint64, sorted ascending, shape (n_valid_kmers,).
        Returns np.empty(0, dtype=np.uint64) when:
            - len(normalised_seq) < k, OR
            - all k-mer windows contain at least one non-ACGU byte.

    Raises:
        ValueError: when k > 32 (would overflow the uint64 packing).
    """
    if k > 32:
        raise ValueError(f"_kmer_set: k must be <= 32 for 2-bit uint64 packing; got {k}")
    raw = _normalize(seq)
    if len(raw) < k:
        return np.empty(0, dtype=np.uint64)
    codes = _LOOKUP[np.frombuffer(raw, dtype=np.uint8)]              # uint8 [n_bases]
    windows = sliding_window_view(codes, k)                          # uint8 view [n_kmers, k]
    valid = (windows < 4).all(axis=1)                                # bool   [n_kmers]
    if not valid.any():
        return np.empty(0, dtype=np.uint64)
    valid_windows = windows[valid].astype(np.uint64, copy=False)     # uint64 [n_valid, k]
    powers = (np.uint64(1) << (np.arange(k, dtype=np.uint64) * 2))[::-1]  # 4^(k-1) ... 4^0
    packed = (valid_windows * powers).sum(axis=1)                    # uint64 [n_valid]
    return np.unique(packed)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_index(
    corpus_dir: str | Path,
    *,
    k: int = DEFAULT_K,
    max_sequences: int | None = None,
) -> dict:
    """Build a k-mer Jaccard inverted index from a directory of *.txt files.

    Reads all *.txt files in sorted filename order; each non-empty line is one
    sequence.  max_sequences caps the total sequences read across all files
    (developer / CI iteration; reads first N sequences in sorted file + line
    order).  None reads the entire corpus.

    Memory note: For the full 22M-seq MARS corpus the
    two parallel Python lists for (kmer_hash, seq_id) pairs can require tens
    of GB of RAM.  Always use max_sequences for CI and development.

    Args:
        corpus_dir:     Directory containing *.txt files (one sequence per line).
        k:              k-mer length. Default 15.
        max_sequences:  Optional cap on number of sequences read.

    Returns:
        dict with keys:
            "kmer_keys":             uint64[K]            sorted unique k-mer hashes
            "postings_offsets":      int64[K+1]           CSR-style boundaries
            "postings_seqids":       int32[N_total_postings]   per-kmer sorted seq_id arrays
            "mars_seq_kmer_counts":  int32[N_seqs]        |M_i| per MARS sequence
            "_meta":                 dict   parsed JSON header

    Raises:
        FileNotFoundError: when corpus_dir is not a directory.
        ValueError:        when corpus_dir contains no *.txt files or no sequences,
                           or when no valid k-mers are found in the corpus.
    """
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.is_dir():
        raise FileNotFoundError(
            f"build_index: corpus_dir {corpus_dir} is not a directory"
        )

    # Collect sequences across all .txt files in sorted filename order.
    sequences: list[str] = []
    for txt_file in sorted(corpus_dir.glob("*.txt")):
        with open(txt_file, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        for line in lines:
            if line:  # skip blank lines
                sequences.append(line)
        if max_sequences is not None and len(sequences) >= max_sequences:
            sequences = sequences[:max_sequences]
            break

    if not sequences:
        raise ValueError(
            f"build_index: corpus_dir {corpus_dir} contained no sequences"
        )

    n_seqs = len(sequences)
    mars_seq_kmer_counts = np.zeros(n_seqs, dtype=np.int32)

    # Pass 1 — collect per-sequence k-mer arrays. Held as a list of numpy
    # arrays (NOT Python int lists) so the final concatenation has zero
    # per-int Python-object overhead. Memory is bounded by the sum of unique
    # k-mers across the corpus times 8 bytes (uint64), not by per-pair Python
    # object slop.
    per_seq_kmers: list[np.ndarray] = []
    for seq_id, seq in enumerate(sequences):
        kset = _kmer_set(seq, k)
        mars_seq_kmer_counts[seq_id] = int(kset.size)
        per_seq_kmers.append(kset)

    if mars_seq_kmer_counts.sum() == 0:
        raise ValueError(
            f"build_index: no valid k-mers in {n_seqs} sequences "
            f"(k={k}; check k-mer length vs sequence lengths)"
        )

    # Pass 2 — sort by kmer code and build CSR postings structure.
    # Keep codes as uint64 and seq_ids as int32 in separate arrays.
    hashes_arr = np.concatenate(per_seq_kmers).astype(np.uint64, copy=False)
    seqids_arr = np.repeat(
        np.arange(n_seqs, dtype=np.int32),
        mars_seq_kmer_counts,
    )
    # Free the per-sequence list before the sort allocation peaks.
    del per_seq_kmers
    sort_idx = np.argsort(hashes_arr, kind="stable")
    sorted_hashes = hashes_arr[sort_idx]
    sorted_seqids = seqids_arr[sort_idx]

    kmer_keys, _, counts = np.unique(
        sorted_hashes,
        return_inverse=True,
        return_counts=True,
    )
    postings_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    postings_seqids = sorted_seqids

    # Build the header dict.  Keys are sorted alphabetically so that
    # str(_meta) == str(json.loads(json.dumps(_meta, sort_keys=True))).
    # This ensures test_save_load_roundtrip's str() comparison holds even
    # when the test does not use .item() (the dict path, not the 0-d numpy path).
    header_raw = {
        "build_timestamp": datetime.now(timezone.utc).isoformat(),
        "corpus_dir": str(corpus_dir),
        "k": int(k),
        "n_seqs": int(n_seqs),
        "schema_version": SCHEMA_VERSION,
    }

    return {
        "kmer_keys": kmer_keys,
        "postings_offsets": postings_offsets,
        "postings_seqids": postings_seqids,
        "mars_seq_kmer_counts": mars_seq_kmer_counts,
        "_meta": header_raw,
    }


def save(index: dict, output_path: str | Path) -> Path:
    """Atomic NPZ save mirroring baselines_cache.save byte-shape verbatim.

    Writes to ``{output_path}.tmp.npz`` via ``np.savez_compressed``, runs an
    integrity ``stat()`` check (zero-byte guard), and renames via
    ``Path.replace``.  The whole sequence is wrapped in ONE
    ``try/except BaseException`` handler so that any failure (including
    ``KeyboardInterrupt`` and ``SystemExit``) cleans up the ``.tmp.npz``.

    The ``_meta`` JSON header is serialised via
    ``json.dumps(header, sort_keys=True)`` for byte-determinism.

    Args:
        index:        Dict returned by ``build_index`` (or loaded by ``load``).
        output_path:  Destination path for the ``.npz`` file.

    Returns:
        The final output_path (as a ``pathlib.Path``).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    part = output_path.with_suffix(output_path.suffix + ".tmp.npz")
    # 0-d unicode array for byte-determinism.
    meta_array = np.array(json.dumps(index["_meta"], sort_keys=True))
    arrays = {
        key: index[key]
        for key in ("kmer_keys", "postings_offsets", "postings_seqids", "mars_seq_kmer_counts")
    }
    try:
        np.savez_compressed(part, _meta=meta_array, **arrays)
        if part.stat().st_size == 0:
            raise RuntimeError(
                f"mars_index.save: integrity check failed for {output_path} "
                f"(zero bytes after savez_compressed)"
            )
        part.replace(output_path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return output_path


def load(input_path: str | Path) -> dict:
    """Load NPZ; reconstructs index dict with arrays + parsed _meta dict.

    Opens the file with ``allow_pickle=False`` for safety.  Returns a dict
    with the four arrays (``.copy()`` so the file handle can close cleanly)
    plus ``"_meta"`` as a parsed Python dict.

    Args:
        input_path: Path to a ``.npz`` file written by ``save``.

    Returns:
        dict with keys: kmer_keys, postings_offsets, postings_seqids,
        mars_seq_kmer_counts, _meta (parsed dict).

    Raises:
        FileNotFoundError: when input_path does not exist.
        ValueError:        when _meta key is missing or schema_version mismatches.
    """
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(
            f"mars_index.load: {input_path} does not exist"
        )
    with np.load(input_path, allow_pickle=False) as z:
        if "_meta" not in z.files:
            raise ValueError(
                f"mars_index.load: {input_path} missing _meta header"
            )
        # 0-d <U... array — .item() gives the scalar string.
        meta_str = str(z["_meta"].item())
        meta = json.loads(meta_str)
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"mars_index.load: schema_version mismatch in {input_path} "
                f"(expected {SCHEMA_VERSION!r}, got {meta.get('schema_version')!r})."
            )
        # Validate presence of all required array keys.
        required = ("kmer_keys", "postings_offsets", "postings_seqids", "mars_seq_kmer_counts")
        for key in required:
            if key not in z.files:
                raise ValueError(
                    f"mars_index.load: {input_path} missing required array {key!r}"
                )
        result = {key: z[key].copy() for key in required}
    result["_meta"] = meta
    return result


def query_distance(index: dict, sequence: str) -> tuple[float, int]:
    """Return (jaccard_distance, nearest_seq_id).

    Vectorised implementation:
    binary-search query k-mers in sorted kmer_keys, gather postings via CSR
    offsets, then count intersection sizes with ``np.unique(return_counts=True)``
    and compute Jaccard distance over the union with precomputed
    ``mars_seq_kmer_counts``.

    Special cases:
        - sequence with no valid k-mers (length < k after degap, or all
          k-mers contain ambiguity codes) -> (1.0, -1).
        - no shared k-mers with any indexed sequence -> (1.0, -1).

    Args:
        index:    dict returned by ``build_index`` or ``load``.
        sequence: RNA / DNA sequence string (gaps, lowercase, T all handled).

    Returns:
        (jaccard_distance, nearest_seq_id) as (float, int).
        jaccard_distance is in [0.0, 1.0]; nearest_seq_id is -1 on no-match.
    """
    q = _kmer_set(sequence, k=int(index["_meta"]["k"]))
    if q.size == 0:
        return (1.0, -1)

    kmer_keys: np.ndarray = index["kmer_keys"]        # uint64[K], sorted
    offsets: np.ndarray = index["postings_offsets"]    # int64[K+1]
    seqids: np.ndarray = index["postings_seqids"]      # int32[N_total]
    counts: np.ndarray = index["mars_seq_kmer_counts"] # int32[N_seqs]

    # Step 1: locate query k-mers in the index via binary search.
    pos = np.searchsorted(kmer_keys, q)   # int64[Q]
    in_range = pos < kmer_keys.size
    found = np.zeros_like(q, dtype=bool)
    found[in_range] = kmer_keys[pos[in_range]] == q[in_range]
    matched_pos = pos[found]  # indices into kmer_keys

    if matched_pos.size == 0:
        return (1.0, -1)

    # Step 2: gather all candidate seq_ids from matched posting lists.
    all_candidates = np.concatenate(
        [seqids[offsets[p] : offsets[p + 1]] for p in matched_pos.tolist()]
    )

    if all_candidates.size == 0:
        return (1.0, -1)

    # Step 3: count intersection sizes via np.unique and compute Jaccard.
    unique_sids, intersect = np.unique(all_candidates, return_counts=True)
    q_size = int(q.size)
    union = q_size + counts[unique_sids].astype(np.int64) - intersect.astype(np.int64)
    sim = intersect.astype(np.float64) / union.astype(np.float64)
    dist = 1.0 - sim

    best_idx = int(np.argmin(dist))
    return (float(dist[best_idx]), int(unique_sids[best_idx]))


def query_distances_batch(index: dict, sequences: list[str]) -> np.ndarray:
    """Vectorise query_distance over a list of sequences.

    Returns float64[N] of distances only (seq_ids dropped — call
    query_distance for both).

    Args:
        index:     dict returned by ``build_index`` or ``load``.
        sequences: list of RNA / DNA sequence strings.

    Returns:
        np.ndarray of shape (len(sequences),) dtype float64.
    """
    distances = np.empty(len(sequences), dtype=np.float64)
    for i, seq in enumerate(sequences):
        distances[i] = query_distance(index, seq)[0]
    return distances
