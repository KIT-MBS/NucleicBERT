"""download — Rfam MSA download, format conversion, and tier manifest loading.

Covers fetch, manifests, Stockholm -> FASTA conversion, and
SS_cons -> contact pairs.

Stdlib + numpy only. No torch.

Public API
----------
fetch_rfam_msa(accession, dest_dir, msa_type='seed') -> Path
    Atomic, idempotent Rfam Stockholm download. Writes
    ``{dest_dir}/{accession}/alignment.stk`` via ``.part``-rename. Re-running
    with the same accession skips the HTTP request and logs to stderr.
    Exponential backoff (2s/4s/8s) on HTTP 429/503 across 3 attempts, then
    raises ``RuntimeError``. All other HTTP errors raise immediately.
    A 1.0-second pause between consecutive HTTP calls in the same Python
    process keeps us under Rfam's undocumented rate limit. Gzip is
    handled via ``Content-Encoding: gzip`` header OR ``\\x1f\\x8b`` magic
    bytes. Body is integrity-checked for the Stockholm ``//``
    terminator before the atomic rename.

load_tier_manifest(tier) -> list[dict]
    Loads ``data/manifests/{tier}.json`` for ``tier`` in ``{small, medium,
    large}``. Validates the manifest schema (every required top-level key
    present, every required filter key present) and crashes loudly on
    missing keys, naming both the file path and the missing key. Returns
    the parsed list unchanged — no defaulting, no normalization.

stockholm_to_fasta(stk_path, out_path=None) -> tuple[Path, np.ndarray]
    Convert an aligned Stockholm file to aligned FASTA whose alphabet is
    strictly ``{A, C, G, U, T, -}``. Steps: uppercase, then map
    ``.`` -> ``-``, then drop columns containing any other character from
    every sequence simultaneously (column-wise strip preserves the
    equal-length invariant). Returns the output FASTA path AND the int
    array of kept Stockholm column indices, which ``parse_ss_cons`` uses
    to re-map SS_cons coordinates onto the post-strip alignment.

parse_ss_cons(stk_path, kept_cols=None) -> list[tuple[int, int]]
    Parse the ``#=GC SS_cons`` consensus secondary structure into a list
    of ``(i, j)`` base-pair tuples. Four independent stacks match the four
    standard WUSS bracket types ``()``, ``[]``, ``{}``, ``<>``.
    Pseudoknot letters are skipped. With ``kept_cols``, output is
    re-indexed onto post-strip FASTA coordinates and pairs referencing
    stripped columns are dropped with an aggregate stderr warning.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

_RFAM_URL_TEMPLATE = (
    "https://rfam.org/family/{accession}/alignment"
    "?acc={accession}&format=stockholm&download=1&alnType={msa_type}"
)
_VALID_TIERS: tuple[str, ...] = ("small", "medium", "large", "low_meff")
_MANIFEST_REQUIRED_KEYS: tuple[str, ...] = (
    "accession",
    "description",
    "msa_type",
    "citation",
    "expected_n_seqs",
    "filters",
)
_MANIFEST_FILTER_REQUIRED_KEYS: tuple[str, ...] = (
    "min_seqs",
    "max_gap_frac",
    "max_sequences",
)
_HTTP_TIMEOUT_SECONDS: float = 30.0
_RETRY_STATUS_CODES: tuple[int, ...] = (429, 503)
_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (2.0, 4.0, 8.0)
_INTER_REQUEST_DELAY_SECONDS: float = 1.0
_MANIFESTS_DIR = Path(__file__).resolve().parents[2] / "data" / "manifests"

# Module-level inter-request counter. Incremented per HTTP attempt;
# triggers a 1.0-s pause at the START of any fetch call after the first.
_request_count: int = 0


# ---------------------------------------------------------------------------
# Tier manifest loading
# ---------------------------------------------------------------------------


def load_tier_manifest(tier: str) -> list[dict]:
    """Load and validate a curated tier manifest.

    Args:
        tier: One of ``"small"``, ``"medium"``, ``"large"``.
    Returns:
        Parsed JSON list (one entry per Rfam family); no defaulting.
    Raises:
        ValueError: tier is unknown OR the manifest is missing a required key.
        FileNotFoundError / json.JSONDecodeError: propagated as-is.

    Test hook: when env var
    ``NB_TIER_MANIFEST_OVERRIDE`` is set to an absolute path, load that
    file instead of ``data/manifests/{tier}.json``. This allows
    mpiexec-gated subprocess tests to inject a
    multi-family fixture manifest without relying on in-process
    monkeypatches that do not cross subprocess boundaries. The ``tier``
    argument is still validated against ``_VALID_TIERS`` (so callers
    cannot pass arbitrary strings), but the tier name is not used to
    resolve the path. The override file is still validated against the
    manifest schema (every required top-level key present, every required
    filter key present) and FileNotFoundError / json.JSONDecodeError
    propagate unchanged (fail loudly).
    """
    if tier not in _VALID_TIERS:
        raise ValueError(
            f"Unknown tier {tier!r}; valid tiers are {_VALID_TIERS}"
        )
    override = os.environ.get("NB_TIER_MANIFEST_OVERRIDE")
    if override:  # non-empty string
        path = Path(override)
    else:
        path = _MANIFESTS_DIR / f"{tier}.json"
    data = json.loads(path.read_text())

    for i, entry in enumerate(data):
        for key in _MANIFEST_REQUIRED_KEYS:
            if key not in entry:
                raise ValueError(
                    f"manifest {path} entry {i} missing required key {key!r}"
                )
        for key in _MANIFEST_FILTER_REQUIRED_KEYS:
            if key not in entry["filters"]:
                raise ValueError(
                    f"manifest {path} entry {i} filters missing required key {key!r}"
                )
    return data


# ---------------------------------------------------------------------------
# Rfam fetch
# ---------------------------------------------------------------------------


def fetch_rfam_msa(
    accession: str,
    dest_dir: Path | str,
    msa_type: str = "seed",
) -> Path:
    """Download a Rfam Stockholm alignment, idempotently and atomically.

    Writes ``{dest_dir}/{accession}/alignment.stk``. If the target already
    exists, the HTTP request is skipped and the existing path is returned.
    The ``.part`` → rename pattern ensures a crashed download
    never leaves a half-written final file: a stray ``.part`` from a prior
    crash is overwritten on the next run (idempotency is keyed on the
    final target only).

    Args:
        accession: Rfam family ID, e.g. ``"RF00005"``.
        dest_dir: Parent directory; per-family subdirectory is created.
        msa_type: ``"seed"`` (default) or ``"full"``.
    Returns:
        Path to the final ``alignment.stk`` file.
    Raises:
        RuntimeError: HTTP failure (3x 429/503, or any 4xx/5xx other than
            429/503), or downloaded body fails Stockholm ``//`` terminator
            integrity check.
    """
    global _request_count

    dest_dir = Path(dest_dir)
    family_dir = dest_dir / accession
    family_dir.mkdir(parents=True, exist_ok=True)
    target = family_dir / "alignment.stk"

    # Idempotency: only the final target counts. A stray .part is ignored
    # so a prior crash cannot block re-download.
    if target.exists():
        sys.stderr.write(
            f"fetch_rfam_msa: skip: {target} already exists\n"
        )
        return target

    # Inter-request rate-limit pause. Skipped for the very first
    # request in a Python session.
    if _request_count > 0:
        time.sleep(_INTER_REQUEST_DELAY_SECONDS)

    url = _RFAM_URL_TEMPLATE.format(accession=accession, msa_type=msa_type)

    body: bytes | None = None
    content_encoding: str | None = None
    for attempt in range(3):
        _request_count += 1
        try:
            response = urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT_SECONDS)
        except urllib.error.HTTPError as e:
            if e.code in _RETRY_STATUS_CODES:
                if attempt < 2:
                    time.sleep(_RETRY_BACKOFF_SECONDS[attempt])
                    continue
                raise RuntimeError(
                    f"fetch_rfam_msa: {accession} failed after 3 attempts; "
                    f"last status {e.code}"
                ) from e
            # Non-retryable HTTP error (404, other 4xx/5xx).
            raise RuntimeError(
                f"fetch_rfam_msa: {accession} HTTP {e.code} at {url}"
            ) from e
        body = response.read()
        # urllib HTTPResponse.headers is a Message object that supports .get().
        try:
            content_encoding = response.headers.get("Content-Encoding")
        except AttributeError:
            content_encoding = None
        break

    # Belt-and-braces: the loop guarantees body is set or has raised, but
    # an explicit assert satisfies type checkers and crashes loudly if the
    # invariant ever changes.
    assert body is not None, "fetch_rfam_msa: retry loop exited with no body"

    # Gzip handling: honor explicit header AND magic-byte fallback.
    if content_encoding == "gzip" or body.startswith(b"\x1f\x8b"):
        body = gzip.decompress(body)

    # Atomic write: write .part → integrity check → rename.
    part_path = family_dir / "alignment.stk.part"
    part_path.write_bytes(body)

    # Stockholm integrity: non-empty, ends with "//\n" (or just "//").
    if len(body) == 0 or not body.rstrip(b"\n").endswith(b"//"):
        try:
            part_path.unlink()
        except FileNotFoundError:
            pass
        raise RuntimeError(
            f"fetch_rfam_msa: {accession} downloaded body failed Stockholm "
            f"integrity check (size={len(body)}, terminator={body[-10:]!r})"
        )

    part_path.replace(target)
    return target


# ---------------------------------------------------------------------------
# Stockholm -> FASTA conversion
# ---------------------------------------------------------------------------

# Authoritative output alphabet — exactly matches msa_baselines.ALPHABET keys
# (`A`, `C`, `G`, `U`, `T`) plus the gap symbol. Any column containing any
# other character (after uppercase + `.` -> `-`) is dropped wholesale.
_FASTA_ALLOWED_CHARS: frozenset[str] = frozenset("ACGUT-")


def stockholm_to_fasta(
    stk_path: Path | str,
    out_path: Path | str | None = None,
) -> tuple[Path, np.ndarray]:
    """Convert an Rfam Stockholm alignment to aligned FASTA with ACGUT- alphabet.

    Args:
        stk_path: Path to a Stockholm-format alignment.
        out_path: Optional output FASTA path. Defaults to
            ``stk_path.with_suffix('.fasta')`` (default).
    Returns:
        Tuple ``(fasta_path, kept_cols)`` where ``kept_cols`` is an int64
        ndarray of original Stockholm column indices that survived the
        per-column keep-mask. ``len(kept_cols)`` equals the post-strip
        FASTA sequence length.
    Raises:
        ValueError: no sequences found in the input, OR the parsed Stockholm
            sequences have non-uniform raw length (would mean malformed
            input — Stockholm is by definition aligned).
        AssertionError: a post-strip invariant fails. Crash loudly
            — these should never fire if the keep-mask is
            correct.
        RuntimeError: the written FASTA failed its size/header integrity
            check just before atomic rename.
    """
    stk_path = Path(stk_path)

    # --- Parse Stockholm body: same-name lines concatenated in first-seen order. ---
    seqs: dict[str, list[str]] = {}
    seq_order: list[str] = []
    for line_no, raw in enumerate(stk_path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line == "//":
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(
                f"stockholm_to_fasta: malformed Stockholm body line in {stk_path} "
                f"at line {line_no}: expected 2 fields, got {len(parts)}"
            )
        name, chunk = parts
        if name not in seqs:
            seqs[name] = []
            seq_order.append(name)
        seqs[name].append(chunk)

    raw_seqs = ["".join(seqs[n]) for n in seq_order]
    if not raw_seqs:
        raise ValueError(
            f"stockholm_to_fasta: no sequences found in {stk_path}"
        )

    # --- Step 1+2: uppercase, then `.` -> `-`. ---
    norm_seqs = [s.upper().replace(".", "-") for s in raw_seqs]

    # Stockholm is by definition aligned: every body sequence MUST be the
    # same length. If not, crash loudly — there's no recovery path.
    lengths = {len(s) for s in norm_seqs}
    if len(lengths) != 1:
        raise ValueError(
            f"stockholm_to_fasta: Stockholm input has non-uniform sequence "
            f"lengths {sorted(lengths)} in {stk_path}"
        )
    L = next(iter(lengths))

    # --- Step 3: per-column keep mask (column kept iff every residue
    # is in the allowed alphabet). Column-wise strip preserves the
    # equal-length invariant. ---
    arr = np.array([list(s) for s in norm_seqs])  # [N, L] dtype=<U1
    allowed_arr = np.array(sorted(_FASTA_ALLOWED_CHARS))
    # Per-column: True iff every cell in that column is in allowed_arr.
    # np.isin returns [N, L] bool; .all(axis=0) reduces to [L] bool.
    keep = np.isin(arr, allowed_arr).all(axis=0)
    kept_cols = np.nonzero(keep)[0].astype(np.int64)

    # --- Step 4: build stripped sequences. ---
    stripped = ["".join(arr[n, keep]) for n in range(arr.shape[0])]

    # --- Post-assertions (crash loudly). ---
    joined = "".join(stripped)
    if "." in joined:
        raise AssertionError(
            "stockholm_to_fasta: '.' survived strip"
        )
    bad_chars = set(joined) - _FASTA_ALLOWED_CHARS
    if bad_chars:
        raise AssertionError(
            f"stockholm_to_fasta: out-of-alphabet chars {bad_chars!r} "
            f"survived strip"
        )
    if len({len(s) for s in stripped}) != 1:
        raise AssertionError(
            "stockholm_to_fasta: unequal sequence lengths after strip"
        )
    if len(stripped) < 1:
        raise AssertionError(
            "stockholm_to_fasta: zero sequences after strip"
        )

    # --- Atomic write (.part -> integrity check -> rename). ---
    if out_path is None:
        out_path = stk_path.with_suffix(".fasta")
    out_path = Path(out_path)
    part = out_path.with_suffix(out_path.suffix + ".part")

    expected_size = 0
    wrote_header = False
    with open(part, "wb") as f:
        for name, seq in zip(seq_order, stripped):
            record = f">{name}\n{seq}\n".encode("utf-8")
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
            f"stockholm_to_fasta: FASTA integrity check failed for {out_path} "
            f"(size={file_size}, expected_size={expected_size}, header={wrote_header})"
        )

    part.replace(out_path)
    return out_path, kept_cols


# ---------------------------------------------------------------------------
# SS_cons parsing
# ---------------------------------------------------------------------------

# Four standard WUSS bracket types matched independently. Pseudoknot
# letters (Aa, Bb, ...) are explicitly NOT supported: treated as
# non-pairing characters, no error.
_SS_CONS_BRACKET_PAIRS: dict[str, str] = {"(": ")", "[": "]", "{": "}", "<": ">"}
_SS_CONS_OPENERS: frozenset[str] = frozenset(_SS_CONS_BRACKET_PAIRS.keys())
_SS_CONS_CLOSERS: dict[str, str] = {v: k for k, v in _SS_CONS_BRACKET_PAIRS.items()}


def parse_ss_cons(
    stk_path: Path | str,
    kept_cols: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Parse the ``#=GC SS_cons`` consensus structure into base-pair tuples.

    Args:
        stk_path: Path to a Stockholm-format alignment.
        kept_cols: Optional int array of original Stockholm column indices
            (typically the second return value of ``stockholm_to_fasta``).
            When provided, output indices are re-mapped to post-strip FASTA
            coordinates and pairs referencing stripped columns are dropped
            with an aggregate stderr warning. When ``None``, output
            indices are raw Stockholm column indices.
    Returns:
        List of ``(i, j)`` tuples (0-indexed, ``i < j``, no ``(j, i)``
        mirror). Order is sorted by the opener column for stable emission.
    Raises:
        ValueError: any closer with no matching opener, or any opener that
            is never closed. Message names the offending column.
    """
    stk_path = Path(stk_path)

    # Concatenate all #=GC SS_cons lines (Stockholm wraps long alignments).
    ss_parts: list[str] = []
    with open(stk_path) as f:
        for raw in f:
            line = raw.rstrip("\n")
            if line.startswith("#=GC SS_cons"):
                tokens = line.split()
                # Tokens: ['#=GC', 'SS_cons', <chunk1>, <chunk2>, ...]
                if len(tokens) >= 3:
                    ss_parts.append("".join(tokens[2:]))
    ss = "".join(ss_parts)

    # Four-stack matcher.
    stacks: dict[str, list[int]] = {o: [] for o in _SS_CONS_OPENERS}
    raw_pairs: list[tuple[int, int]] = []
    for col, ch in enumerate(ss):
        if ch in _SS_CONS_OPENERS:
            stacks[ch].append(col)
        elif ch in _SS_CONS_CLOSERS:
            opener = _SS_CONS_CLOSERS[ch]
            if not stacks[opener]:
                raise ValueError(
                    f"parse_ss_cons: unmatched closer {ch!r} at column "
                    f"{col} in {stk_path}"
                )
            i = stacks[opener].pop()
            raw_pairs.append((i, col))
        # All other characters (`.`, `,`, `-`, `_`, `:`, WUSS pseudoknot
        # letters Aa/Bb/...) are non-pairing and skipped silently.

    # Detect unmatched openers (any stack still non-empty at end).
    for opener, stk in stacks.items():
        if stk:
            raise ValueError(
                f"parse_ss_cons: unmatched opener {opener!r} at column "
                f"{stk[0]} in {stk_path}"
            )

    # Stable order by opener column.
    raw_pairs.sort()

    if kept_cols is None:
        return raw_pairs

    # Re-index onto post-strip FASTA coordinates; drop pairs whose
    # opener or closer was stripped.
    kept_idx_lookup = {int(c): k for k, c in enumerate(np.asarray(kept_cols).tolist())}
    filtered: list[tuple[int, int]] = []
    dropped = 0
    for i, j in raw_pairs:
        if i in kept_idx_lookup and j in kept_idx_lookup:
            filtered.append((kept_idx_lookup[i], kept_idx_lookup[j]))
        else:
            dropped += 1
    if dropped > 0:
        sys.stderr.write(
            f"parse_ss_cons: dropped {dropped} contacts referencing "
            f"stripped columns\n"
        )
    return filtered
