"""prepare — MSA preparation and quality filters.

Pure-function module (stdlib + numpy + fasta_utils + msa_baselines). No
torch. Transforms an aligned FASTA (from stockholm_to_fasta) into an analysis-ready
alignment.filtered.fasta plus metadata.json sidecar.

Public functions:
    filter_msa  — column-wise gap strip + max_sequences cap + min_seqs gate
                  with atomic .tmp.fa -> target rename.
    validate_aligned_fasta  — equal-length + non-empty + optional min_seqs.
    compute_metadata  — build the 6-key metadata dict.
    write_metadata  — atomic .tmp.json -> target rename.

#! All filters operate on the full [N, L] alignment matrix — never per
#! sequence. Per-sequence column filtering breaks the equal-length
#! invariant.
#! max_sequences is applied FIRST so downstream reweighting
#! stays bounded in both compute cost and temporary block memory.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta
from nucleicbert.coevolution.msa_baselines import MSABaselines


def filter_msa(
    fasta_path: Path | str,
    *,
    min_seqs: int = 50,
    max_gap_frac: float = 0.5,
    max_sequences: int = 500,
    out_path: Path | str | None = None,
    family_name: str | None = None,
) -> tuple[Path, np.ndarray]:
    """Filter an aligned FASTA.

    Pipeline (fixed order):
        1. max_sequences cap (deterministic first-N slice, OOM defense).
        2. Column-wise gap filter: drop columns where `gap_frac >= max_gap_frac`
           (strict `<` keeps). Matrix-wide — never per-sequence.
        3. min_seqs gate against the post-cap/post-column count.
        4. Atomic `.tmp.fa` → integrity check → `Path.replace(target)`.

    Output headers are rewritten as `>seq0`, `>seq1`, ..., `>seq{N-1}` — the
    Rfam identifiers are discarded. Downstream consumers (`MSABaselines`,
    `score_msa`) ignore headers.

    Args:
        fasta_path: Path or str to the input aligned FASTA.
        min_seqs: Minimum number of sequences required after filtering.
            Default 50.
        max_gap_frac: Columns with `gap_frac >= max_gap_frac` are dropped
            (strict `<` keeps). Default 0.5.
        max_sequences: Deterministic first-N slice applied BEFORE any
            numpy allocation. Default 500.
        out_path: Optional output path. Defaults to
            `{fasta_path.parent}/alignment.filtered.fasta`.
        family_name: Optional family identifier for error messages.
            Defaults to `fasta_path.parent.name`.
    Returns:
        Tuple ``(out_path, keep)`` where ``out_path`` is the filtered FASTA
        (always overwritten) and ``keep`` is a length-``L_raw``
        boolean ``np.ndarray`` — True at columns surviving the gap filter,
        False at dropped columns. Callers remap contact indices from the
        pre-filter column space to the post-filter column space via
        ``np.cumsum(keep) - 1`` (see scripts/run_pipeline.py).
    Raises:
        ValueError: input has 0 sequences, zero columns survive the gap
            filter, or the post-filter count is below `min_seqs`. Every
            message names the family.
        RuntimeError: the written FASTA failed its size/header integrity
            check before the atomic rename.
        OSError: any filesystem error during rename propagates after the
            `.tmp.fa` sibling is cleaned up.
    """
    fasta_path = Path(fasta_path)
    family = family_name or fasta_path.parent.name

    # --- Parse input; catch empty-input degeneracy BEFORE any numpy allocation. ---
    raw_seqs = parse_aligned_fasta(fasta_path)
    if len(raw_seqs) == 0:
        # parse_aligned_fasta already raises on truly-empty files, but this
        # guard also catches headers-only files that degenerate to [] and
        # keeps the error family-named.
        raise ValueError(
            f"filter_msa: {family} has 0 sequences in input FASTA {fasta_path}"
        )

    # --- Step 1: max_sequences cap. ---
    # MUST precede any numpy [N, L] allocation.
    seqs = raw_seqs[:max_sequences]

    # --- Step 2: column-wise gap filter. ---
    arr = np.array([list(s) for s in seqs])          # [N, L] dtype=<U1
    gap_frac = (arr == '-').mean(axis=0)             # [L] float64
    keep = gap_frac < max_gap_frac                   # [L] bool, STRICT <

    if keep.sum() == 0:
        # Crash loudly before writing anything.
        raise ValueError(
            f"filter_msa: {family} has zero columns surviving "
            f"max_gap_frac={max_gap_frac} (every column has gap_frac >= {max_gap_frac})"
        )

    filtered_seqs = [''.join(arr[n, keep]) for n in range(arr.shape[0])]

    # --- Step 3: min_seqs gate (counted after cap and column filter). ---
    n_final = len(filtered_seqs)
    if n_final < min_seqs:
        raise ValueError(
            f"filter_msa: {family} has {n_final} sequences "
            f"after cap ({max_sequences}) and column filter, "
            f"below min_seqs={min_seqs}"
        )

    # --- Resolve output path AFTER all gates pass. ---
    if out_path is None:
        out_path = fasta_path.parent / "alignment.filtered.fasta"
    out_path = Path(out_path)
    part = out_path.with_suffix(out_path.suffix + ".tmp.fa")

    # --- Atomic write: .tmp.fa → integrity check → replace. ---
    expected_size = 0
    wrote_header = False
    with open(part, "wb") as f:
        for i, seq in enumerate(filtered_seqs):
            record = f">seq{i}\n{seq}\n".encode("ascii")
            f.write(record)
            expected_size += len(record)
            wrote_header = True

    file_size = part.stat().st_size
    if file_size != expected_size or not wrote_header:
        try:
            part.unlink()
        except FileNotFoundError:
            pass
        raise RuntimeError(
            f"filter_msa: FASTA integrity check failed for {out_path} "
            f"(size={file_size}, expected_size={expected_size}, header={wrote_header})"
        )

    # Clean up .tmp.fa if rename itself fails so the
    # filesystem never accumulates orphaned temp files. BaseException catches
    # KeyboardInterrupt too; the bare `raise` preserves crash-loudly semantics.
    try:
        part.replace(out_path)
    except BaseException:
        try:
            part.unlink()
        except FileNotFoundError:
            pass
        raise
    return out_path, keep


def _read_length_histogram(fasta_path: Path) -> dict[int, int]:
    """Return {sequence_length: count} by re-reading the FASTA without the
    equal-length assertion.

    Used only by validate_aligned_fasta's error path when parse_aligned_fasta
    raised 'Sequences have different lengths'. Mirrors
    fasta_utils.parse_aligned_fasta's line-handling (strip, skip blanks,
    uppercase body, headers start records) but skips the length check so the
    caller can enumerate the actual per-length distribution for the diagnostic.
    """
    histogram: dict[int, int] = {}
    current: list[str] = []
    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    length = sum(len(x) for x in current)
                    histogram[length] = histogram.get(length, 0) + 1
                current = []
            else:
                current.append(line.upper())
    if current:
        length = sum(len(x) for x in current)
        histogram[length] = histogram.get(length, 0) + 1
    return histogram


def validate_aligned_fasta(
    fasta_path: Path | str,
    *,
    min_seqs: int | None = None,
) -> None:
    """Validate an aligned FASTA for non-empty + equal-length + (optional) min count.

    Wraps parse_aligned_fasta (fasta_utils) with a richer diagnostic on the
    unequal-length failure path. Does NOT re-check the alphabet
    — stockholm_to_fasta already enforces {A,C,G,U,T,-}.

    Three checks:
        1. Non-empty: propagates parse_aligned_fasta's "contained no sequences"
           ValueError unchanged (the parser already names the path).
        2. Equal lengths: on the parser's "different lengths" ValueError, this
           function re-reads the file to build a per-length histogram and
           re-raises with the format
           ``validate_aligned_fasta: {path}: non-uniform lengths {L1: N1 seqs, ...}``.
        3. Optional min_seqs: if not None and ``len(seqs) < min_seqs``, raises
           ValueError naming the path, observed count, and threshold.

    Args:
        fasta_path: Path or str to an aligned FASTA file.
        min_seqs: Optional minimum sequence count. When None (default), the
            count check is skipped entirely.

    Returns:
        None on success (POSIX "no news is good news").

    Raises:
        ValueError: on empty file, non-uniform lengths (with histogram), or
            count below min_seqs.
        FileNotFoundError: propagated from ``open``.
    """
    fasta_path = Path(fasta_path)
    try:
        seqs = parse_aligned_fasta(fasta_path)
    except ValueError as exc:
        msg = str(exc)
        if "different lengths" in msg:
            # Rebuild the per-length histogram by re-reading the file without
            # the equal-length assertion.
            histogram = _read_length_histogram(fasta_path)
            hist_str = ", ".join(
                f"{length}: {count} seqs"
                for length, count in sorted(histogram.items())
            )
            raise ValueError(
                f"validate_aligned_fasta: {fasta_path}: non-uniform "
                f"lengths {{{hist_str}}}"
            ) from exc
        # Empty-file ValueError propagates unchanged (parse_aligned_fasta
        # already names the path via "FASTA file {path} contained no sequences").
        raise
    if min_seqs is not None and len(seqs) < min_seqs:
        raise ValueError(
            f"validate_aligned_fasta: {fasta_path}: {len(seqs)} sequences, "
            f"below min_seqs={min_seqs}"
        )
    return None


def compute_metadata(
    fasta_path_raw: Path | str,
    fasta_path_filtered: Path | str,
    filters: dict,
) -> dict:
    """Build the per-family metadata dict.

    Pure function: reads the two FASTAs and constructs an
    MSABaselines on the filtered file to read its ._M_eff. Never writes
    files. Callers use write_metadata(...) to persist the returned dict.

    Args:
        fasta_path_raw: Path to the input FASTA (pre-filter).
        fasta_path_filtered: Path to the filter_msa output FASTA.
        filters: dict echoed verbatim under the "filters" key;
            callers pass the same kwargs they gave to filter_msa
            (min_seqs, max_gap_frac, max_sequences).

    Returns:
        dict with exactly 6 keys: n_seqs_raw, n_seqs_filtered,
        msa_length, gap_cols_removed, m_eff, filters.

    Raises:
        ValueError: if either FASTA is empty (no sequences parsed) —
            the error names the offending path so callers can diagnose.
            NEVER IndexError from raw_seqs[0].
    """
    raw_seqs = parse_aligned_fasta(fasta_path_raw)
    if len(raw_seqs) == 0:
        # Defense in depth: parse_aligned_fasta already raises on truly-empty
        # files, but keep a family/path-named guard here so any future parser
        # change cannot produce a bare IndexError from raw_seqs[0].
        raise ValueError(
            f"compute_metadata: raw FASTA {fasta_path_raw} has 0 sequences"
        )
    filtered_seqs = parse_aligned_fasta(fasta_path_filtered)
    if len(filtered_seqs) == 0:
        raise ValueError(
            f"compute_metadata: filtered FASTA {fasta_path_filtered} has 0 sequences"
        )
    L_raw = len(raw_seqs[0])
    L_filtered = len(filtered_seqs[0])
    # Route m_eff through MSABaselines(...)._M_eff so the JSON cannot
    # drift from what score_msa actually uses downstream.
    baseline = MSABaselines(fasta_path_filtered)
    return {
        "n_seqs_raw": len(raw_seqs),
        "n_seqs_filtered": len(filtered_seqs),
        "msa_length": L_filtered,
        "gap_cols_removed": L_raw - L_filtered,
        "m_eff": float(baseline._M_eff),
        # Shallow copy so callers cannot mutate the returned metadata by
        # mutating their input dict.
        "filters": dict(filters),
    }


def write_metadata(metadata: dict, out_path: Path | str) -> Path:
    """Atomically write metadata dict as JSON.

    Uses .tmp.json -> rename pattern. json.dumps(..., indent=2, sort_keys=True) for deterministic,
    diff-friendly output. Always overwrites existing target.
    On rename failure the .tmp.json file is cleaned up so the filesystem
    does not accumulate orphans.

    Args:
        metadata: dict produced by compute_metadata (or equivalent).
        out_path: target path (typically {family_dir}/metadata.json).

    Returns:
        The target Path after a successful atomic rename.

    Raises:
        RuntimeError: if the temp file is empty after write (integrity
            check failed).
        OSError (or subclass): propagated unchanged from the atomic
            rename step; .tmp.json is removed before re-raise.
    """
    out_path = Path(out_path)
    part = out_path.with_suffix(out_path.suffix + ".tmp.json")
    content = json.dumps(metadata, indent=2, sort_keys=True)
    part.write_text(content)
    body = part.read_bytes()
    if len(body) == 0:
        try:
            part.unlink()
        except FileNotFoundError:
            pass
        raise RuntimeError(
            f"write_metadata: JSON integrity check failed for {out_path}"
        )
    # Clean up .tmp.json on rename failure so the filesystem
    # does not accumulate orphans. BaseException catches KeyboardInterrupt
    # too; the bare `raise` preserves crash-loudly semantics.
    try:
        part.replace(out_path)
    except BaseException:
        try:
            part.unlink()
        except FileNotFoundError:
            pass
        raise
    return out_path


__all__ = [
    "filter_msa",
    "validate_aligned_fasta",
    "compute_metadata",
    "write_metadata",
]
