"""Content-addressable cache for MSA baseline intermediates and matrices.

Torch-free by construction
(stdlib + numpy only). Atomic-write idiom follows
``nucleicbert/coevolution/prepare.py::write_metadata``, extended
to wrap the entire write sequence
(``np.savez_compressed`` + integrity ``stat()`` check + ``Path.replace``)
in ONE ``try/except BaseException`` handler -- prevents orphan ``.tmp.npz``
if ``savez_compressed`` raises mid-write.

Cache key: SHA-256 of the FASTA content bytes + every
``MSABaselines`` kwarg + ``SCHEMA_VERSION``. Path and mtime are NOT in the
key -- a user who ``mv`` s the alignment to another directory MUST hit the
cache; a user who edits the alignment MUST miss it.

Schema versioning: bump ``SCHEMA_VERSION`` on any change to tensor
shapes, dtypes, or stored-key ordering. Prior caches then crash with a
``ValueError`` naming both versions -- NO silent recompute.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["SCHEMA_VERSION", "compute_key", "save", "load"]

SCHEMA_VERSION = "baselines-cache/1.0"  # type: str


def _alignment_hash(fasta_path: Path) -> str:
    """SHA-256 hex digest of FASTA content bytes."""
    return hashlib.sha256(Path(fasta_path).read_bytes()).hexdigest()


def compute_key(
    fasta_path: Path | str,
    *,
    pseudocount: float,
    gap_strategy: str,
    reweight_threshold: float,
    gap_filter_threshold: float,
) -> dict[str, Any]:
    """Build the cache header dict. Content-addressable by design.

    Returns a JSON-serialisable dict with exactly these six fields:
    ``schema_version``, ``fasta_sha256``, ``pseudocount``, ``gap_strategy``,
    ``reweight_threshold``, ``gap_filter_threshold``. Path and mtime are NOT
    included -- a moved alignment MUST hit the cache; an edited alignment
    MUST miss.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "fasta_sha256": _alignment_hash(Path(fasta_path)),
        "pseudocount": float(pseudocount),
        "gap_strategy": str(gap_strategy),
        "reweight_threshold": float(reweight_threshold),
        "gap_filter_threshold": float(gap_filter_threshold),
    }


def save(
    cache_path: Path | str,
    arrays: dict[str, np.ndarray],
    header: dict[str, Any],
) -> Path:
    """Atomic write of arrays + header to a single ``.npz`` file.

    Writes to ``{cache_path}.tmp.npz`` via ``np.savez_compressed``, runs an
    integrity ``stat()`` check, and finally renames via ``Path.replace``.
    The whole sequence is wrapped in ONE ``try/except BaseException`` handler
    so that a failure in ``np.savez_compressed``
    or the integrity check ALSO cleans up the ``.tmp.npz``. ``BaseException``
    includes ``KeyboardInterrupt`` and ``SystemExit``; the exception is
    always re-raised.

    ``arrays`` is a dict of name -> ``np.ndarray``. ``header`` becomes a
    0-d unicode array stored under key ``_meta`` via
    ``np.array(json.dumps(header, sort_keys=True))``. ``sort_keys=True`` keeps the
    bytes deterministic across repeat writes with identical inputs.

    Returns the final ``cache_path`` on success; re-raises on failure after
    unlinking ``.tmp.npz``.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    part = cache_path.with_suffix(cache_path.suffix + ".tmp.npz")
    meta_array = np.array(json.dumps(header, sort_keys=True))  # 0-d <U... array
    try:
        # np.savez_compressed: zip container with per-array compression.
        np.savez_compressed(part, _meta=meta_array, **arrays)
        # Integrity check after savez_compressed. A zero-byte file indicates
        # the write bailed mid-stream; treat as error and let the enclosing
        # except unlink .tmp.npz.
        if part.stat().st_size == 0:
            raise RuntimeError(
                f"baselines_cache.save: integrity check failed for {cache_path} "
                f"(zero bytes after savez_compressed)"
            )
        part.replace(cache_path)
    except BaseException:
        # Unlink .tmp.npz on ANY exception anywhere in the write
        # sequence -- savez_compressed, stat(), rename. missing_ok=True
        # avoids an inner try/except.
        part.unlink(missing_ok=True)
        raise
    return cache_path


def load(
    cache_path: Path | str,
    *,
    expected_header: dict[str, Any],
) -> dict[str, np.ndarray] | None:
    """Return arrays dict on exact header match.

    Returns ``None`` only when ``cache_path`` does not exist -- callers treat
    this as a cache miss and proceed to recompute. ANY mismatch against
    ``expected_header`` raises ``ValueError`` naming both cached and
    requested values -- NO silent recompute. Missing ``_meta`` header
    (file was not written by ``save`` or is corrupt) raises ``ValueError``
    containing "no _meta header".

    The loaded ``.npz`` is opened with ``allow_pickle=False`` for safety.
    """
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return None
    z = np.load(cache_path, allow_pickle=False)
    if "_meta" not in z.files:
        raise ValueError(
            f"baselines_cache.load: {cache_path} has no _meta header "
            f"(not a valid baseline cache file)"
        )
    cached = json.loads(str(z["_meta"]))
    mismatches = []
    for key, want in expected_header.items():
        got = cached.get(key)
        if got != want:
            mismatches.append(
                f"  {key}: cached={got!r} requested={want!r}"
            )
    if mismatches:
        joined = "\n".join(mismatches)
        raise ValueError(
            f"baselines_cache.load: {cache_path} header mismatch:\n{joined}\n"
            f"Pass --force-recompute to overwrite."
        )
    return {k: z[k] for k in z.files if k != "_meta"}
