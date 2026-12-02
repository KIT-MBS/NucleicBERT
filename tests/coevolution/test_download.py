"""Tests for nucleicbert.coevolution.download.

All HTTP traffic is mocked via monkeypatch on urllib.request.urlopen — no real
network is touched. The three happy-path load_tier_manifest tests use the
real on-disk manifests under data/manifests/. Schema-error manifest tests
monkeypatch _MANIFESTS_DIR to tmp_path.
"""
from __future__ import annotations

import gzip
import json
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from nucleicbert.coevolution import download
from nucleicbert.coevolution.download import fetch_rfam_msa, load_tier_manifest

# Real Rfam fixture (frozen) — exercises `.` insert-gaps, lowercase,
# and a SS_cons line with `()` and `<>` brackets.
_RF00005_FIXTURE = Path("tests/fixtures/RF00005.seed.stk")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeResponse:
    """Minimal stand-in for the object returned by urllib.request.urlopen."""

    def __init__(self, body: bytes, content_encoding: str | None = None):
        self._body = body
        self.headers = {"Content-Encoding": content_encoding} if content_encoding else {}

    def read(self) -> bytes:
        return self._body


def _http_error(url: str, code: int) -> urllib.error.HTTPError:
    """Build an HTTPError exactly the way urllib raises it."""
    return urllib.error.HTTPError(url, code, f"HTTP {code}", hdrs=None, fp=None)


def _stockholm_body() -> bytes:
    return b"# STOCKHOLM 1.0\nACGU/1-4    ACGU\n#=GC SS_cons   <<>>\n//\n"


@pytest.fixture(autouse=True)
def _reset_request_counter(monkeypatch):
    """Each test starts with _request_count == 0 so inter-request sleep tests are deterministic."""
    monkeypatch.setattr(download, "_request_count", 0)


# ---------------------------------------------------------------------------
# load_tier_manifest — happy paths against real data/manifests/*.json
# ---------------------------------------------------------------------------


def test_load_tier_manifest_small_returns_RF00005():
    entries = load_tier_manifest("small")
    assert isinstance(entries, list)
    assert entries[0]["accession"] == "RF00005"


def test_load_tier_manifest_medium_returns_RF00001():
    entries = load_tier_manifest("medium")
    assert entries[0]["accession"] == "RF00001"


def test_load_tier_manifest_large_returns_RF00010():
    entries = load_tier_manifest("large")
    assert entries[0]["accession"] == "RF00010"


def test_load_tier_manifest_rejects_unknown_tier():
    with pytest.raises(ValueError) as exc_info:
        load_tier_manifest("huge")
    msg = str(exc_info.value)
    assert "huge" in msg
    # Mention of valid tier names so the operator can self-correct.
    for tier in ("small", "medium", "large"):
        assert tier in msg


def test_load_tier_manifest_rejects_missing_required_key(tmp_path, monkeypatch):
    """A manifest missing 'citation' must raise, naming both the key and the file path."""
    monkeypatch.setattr(download, "_MANIFESTS_DIR", tmp_path)
    bad = [
        {
            "accession": "RF00005",
            "description": "tRNA",
            "msa_type": "seed",
            # missing "citation"
            "expected_n_seqs": 200,
            "filters": {"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
        }
    ]
    (tmp_path / "small.json").write_text(json.dumps(bad))
    with pytest.raises((ValueError, KeyError)) as exc_info:
        load_tier_manifest("small")
    msg = str(exc_info.value)
    assert "citation" in msg
    assert "small.json" in msg


def test_load_tier_manifest_rejects_missing_filter_key(tmp_path, monkeypatch):
    """A manifest whose filters block lacks 'max_sequences' must raise naming the key."""
    monkeypatch.setattr(download, "_MANIFESTS_DIR", tmp_path)
    bad = [
        {
            "accession": "RF00005",
            "description": "tRNA",
            "msa_type": "seed",
            "citation": "Morcos et al. 2011",
            "expected_n_seqs": 200,
            "filters": {"min_seqs": 50, "max_gap_frac": 0.5},  # no max_sequences
        }
    ]
    (tmp_path / "small.json").write_text(json.dumps(bad))
    with pytest.raises((ValueError, KeyError)) as exc_info:
        load_tier_manifest("small")
    assert "max_sequences" in str(exc_info.value)


# ---------------------------------------------------------------------------
# fetch_rfam_msa — all HTTP mocked
# ---------------------------------------------------------------------------


def test_fetch_rfam_msa_writes_stockholm_file(tmp_path, monkeypatch):
    body = _stockholm_body()
    seen_urls: list[str] = []

    def fake_urlopen(url, timeout=None):
        seen_urls.append(url)
        return _FakeResponse(body)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    target = fetch_rfam_msa("RF00005", tmp_path)
    assert target.exists()
    assert target.read_bytes() == body
    assert target.name == "alignment.stk"
    assert target.parent == tmp_path / "RF00005"


def test_fetch_rfam_msa_idempotent_skip_logs_to_stderr(tmp_path, monkeypatch, capsys):
    family_dir = tmp_path / "RF00005"
    family_dir.mkdir()
    target = family_dir / "alignment.stk"
    target.write_bytes(_stockholm_body())

    called = []

    def fake_urlopen(url, timeout=None):
        called.append(url)
        return _FakeResponse(_stockholm_body())

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    returned = fetch_rfam_msa("RF00005", tmp_path)
    assert returned == target
    assert called == []  # urlopen NOT called
    captured = capsys.readouterr()
    assert "skip" in captured.err.lower()
    assert "RF00005" in captured.err


def test_fetch_rfam_msa_uses_correct_url(tmp_path, monkeypatch):
    seen: list[str] = []

    def fake_urlopen(url, timeout=None):
        seen.append(url)
        return _FakeResponse(_stockholm_body())

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    fetch_rfam_msa("RF00005", tmp_path, msa_type="seed")
    assert seen == [
        "https://rfam.org/family/RF00005/alignment"
        "?acc=RF00005&format=stockholm&download=1&alnType=seed"
    ]


def test_fetch_rfam_msa_retries_on_429_then_succeeds(tmp_path, monkeypatch):
    body = _stockholm_body()
    attempts = {"n": 0}

    def fake_urlopen(url, timeout=None):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise _http_error(url, 429)
        return _FakeResponse(body)

    sleeps: list[float] = []

    def fake_sleep(seconds):
        sleeps.append(float(seconds))

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", fake_sleep)

    target = fetch_rfam_msa("RF00005", tmp_path)
    assert target.exists()
    assert target.read_bytes() == body
    assert attempts["n"] == 3
    assert sleeps == [2.0, 4.0]


def test_fetch_rfam_msa_gives_up_after_three_429s(tmp_path, monkeypatch):
    def fake_urlopen(url, timeout=None):
        raise _http_error(url, 429)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError) as exc_info:
        fetch_rfam_msa("RF00005", tmp_path)
    msg = str(exc_info.value)
    assert "RF00005" in msg
    assert "429" in msg


def test_fetch_rfam_msa_retries_on_503_like_429(tmp_path, monkeypatch):
    body = _stockholm_body()
    attempts = {"n": 0}

    def fake_urlopen(url, timeout=None):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise _http_error(url, 503)
        return _FakeResponse(body)

    sleeps: list[float] = []
    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda s: sleeps.append(float(s)))

    target = fetch_rfam_msa("RF00005", tmp_path)
    assert target.exists()
    assert attempts["n"] == 3
    assert sleeps == [2.0, 4.0]


def test_fetch_rfam_msa_raises_immediately_on_404(tmp_path, monkeypatch):
    sleeps: list[float] = []

    def fake_urlopen(url, timeout=None):
        raise _http_error(url, 404)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda s: sleeps.append(float(s)))

    with pytest.raises(RuntimeError) as exc_info:
        fetch_rfam_msa("RF00005", tmp_path)
    assert "404" in str(exc_info.value)
    assert sleeps == []  # no retry sleeps


def test_fetch_rfam_msa_integrity_check_rejects_no_terminator(tmp_path, monkeypatch):
    bad_body = b"# STOCKHOLM 1.0\nACGU/1-4    ACGU\n"  # no trailing //

    def fake_urlopen(url, timeout=None):
        return _FakeResponse(bad_body)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError) as exc_info:
        fetch_rfam_msa("RF00005", tmp_path)
    msg = str(exc_info.value)
    assert "RF00005" in msg
    assert "terminator" in msg.lower() or "//" in msg or "integrity" in msg.lower()
    assert not (tmp_path / "RF00005" / "alignment.stk").exists()


def test_fetch_rfam_msa_stray_part_file_overwritten(tmp_path, monkeypatch):
    body = _stockholm_body()
    family_dir = tmp_path / "RF00005"
    family_dir.mkdir()
    stray_part = family_dir / "alignment.stk.part"
    stray_part.write_bytes(b"GARBAGE-FROM-PRIOR-CRASH")

    def fake_urlopen(url, timeout=None):
        return _FakeResponse(body)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    target = fetch_rfam_msa("RF00005", tmp_path)
    assert target.exists()
    assert target.read_bytes() == body  # not the stray garbage


def test_fetch_rfam_msa_honors_gzip_magic_fallback(tmp_path, monkeypatch):
    plaintext = _stockholm_body()
    gz_bytes = gzip.compress(plaintext)
    assert gz_bytes.startswith(b"\x1f\x8b")

    def fake_urlopen(url, timeout=None):
        # No Content-Encoding header — only the magic bytes signal gzip.
        return _FakeResponse(gz_bytes)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    target = fetch_rfam_msa("RF00005", tmp_path)
    assert target.read_bytes() == plaintext


def test_fetch_rfam_msa_honors_gzip_content_encoding_header(tmp_path, monkeypatch):
    """Content-Encoding: gzip header triggers decompression even on bytes lacking the magic prefix."""
    plaintext = _stockholm_body()
    gz_bytes = gzip.compress(plaintext)

    def fake_urlopen(url, timeout=None):
        return _FakeResponse(gz_bytes, content_encoding="gzip")

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    target = fetch_rfam_msa("RF00005", tmp_path)
    assert target.read_bytes() == plaintext


def test_fetch_rfam_msa_one_second_sleep_between_calls_in_session(tmp_path, monkeypatch):
    body = _stockholm_body()

    def fake_urlopen(url, timeout=None):
        return _FakeResponse(body)

    sleeps: list[float] = []
    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda s: sleeps.append(float(s)))

    fetch_rfam_msa("RF00005", tmp_path)
    fetch_rfam_msa("RF00001", tmp_path)
    # First fetch: no inter-request sleep (count starts at 0).
    # Second fetch: exactly one 1.0-second sleep before the request.
    assert sleeps.count(1.0) == 1


# ---------------------------------------------------------------------------
# Synthetic Stockholm helper for stockholm_to_fasta + parse_ss_cons tests
# ---------------------------------------------------------------------------


def _write_stk(
    tmp_path: Path,
    sequences_dict: dict[str, str],
    ss_cons: str | None = None,
    name: str = "synthetic.stk",
) -> Path:
    """Write a minimal Stockholm file under ``tmp_path``.

    ``sequences_dict``: mapping from sequence name to (raw) sequence string.
    ``ss_cons``: optional consensus structure line (must equal sequence length
    when provided). Caller is responsible for ensuring all sequences have the
    same length — the helper deliberately makes no assumption.
    """
    stk = tmp_path / name
    lines: list[str] = ["# STOCKHOLM 1.0"]
    for n, s in sequences_dict.items():
        lines.append(f"{n}    {s}")
    if ss_cons is not None:
        lines.append(f"#=GC SS_cons    {ss_cons}")
    lines.append("//")
    stk.write_text("\n".join(lines) + "\n")
    return stk


# ---------------------------------------------------------------------------
# stockholm_to_fasta tests
# ---------------------------------------------------------------------------


def test_stockholm_to_fasta_real_RF00005_no_insert_gap_chars(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta

    out_path, _kept_cols = stockholm_to_fasta(_RF00005_FIXTURE, out_path=tmp_path / "out.fa")
    from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta

    seqs = parse_aligned_fasta(out_path)
    assert "." not in "".join(seqs)


def test_stockholm_to_fasta_real_RF00005_all_uppercase(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta
    from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta

    out_path, _ = stockholm_to_fasta(_RF00005_FIXTURE, out_path=tmp_path / "out.fa")
    seqs = parse_aligned_fasta(out_path)
    for s in seqs:
        for ch in s:
            assert ch == "-" or ch.isupper(), f"non-uppercase char {ch!r} in output"


def test_stockholm_to_fasta_real_RF00005_alphabet_subset(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta
    from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta

    out_path, _ = stockholm_to_fasta(_RF00005_FIXTURE, out_path=tmp_path / "out.fa")
    seqs = parse_aligned_fasta(out_path)
    assert set("".join(seqs)).issubset({"A", "C", "G", "U", "T", "-"})


def test_stockholm_to_fasta_real_RF00005_equal_length(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta
    from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta

    out_path, kept_cols = stockholm_to_fasta(_RF00005_FIXTURE, out_path=tmp_path / "out.fa")
    seqs = parse_aligned_fasta(out_path)
    lengths = {len(s) for s in seqs}
    assert len(lengths) == 1
    (only_len,) = lengths
    assert only_len == len(kept_cols)


def test_stockholm_to_fasta_real_RF00005_returns_kept_cols_int_array(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta

    out_path, kept_cols = stockholm_to_fasta(_RF00005_FIXTURE, out_path=tmp_path / "out.fa")
    assert isinstance(out_path, Path)
    assert isinstance(kept_cols, np.ndarray)
    assert kept_cols.dtype.kind == "i"
    # strictly increasing
    assert np.all(np.diff(kept_cols) > 0)
    # bounded by raw Stockholm column length: parse the SS_cons line ourselves
    # to learn that L_raw without depending on parse_ss_cons.
    ss_line = next(
        ln for ln in _RF00005_FIXTURE.read_text().splitlines()
        if ln.startswith("#=GC SS_cons")
    )
    L_raw = len("".join(ss_line.split()[2:]))
    assert int(kept_cols.max()) < L_raw
    assert int(kept_cols.min()) >= 0


def test_stockholm_to_fasta_real_RF00005_roundtrips_via_parse_aligned_fasta(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta
    from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta

    out_path, _ = stockholm_to_fasta(_RF00005_FIXTURE, out_path=tmp_path / "out.fa")
    # Must NOT raise (downstream compatibility).
    seqs = parse_aligned_fasta(out_path)
    assert len(seqs) > 0


def test_stockholm_to_fasta_synthetic_strips_dot_and_lowercase(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta
    from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta

    # Normalization order: uppercase, then `.` -> `-`,
    # THEN per-column keep mask. So columns containing only `.` or
    # lowercase ACGU survive (they normalize to `-` or A/C/G/U). A column
    # is dropped only if it contains a character outside {A,C,G,U,T,-}
    # AFTER normalization — e.g. lowercase `n` (uppercases to `N`) or `~`.
    #
    # 6 columns:
    #   col 0: A/A           -> keep
    #   col 1: A/.           -> normalizes to A/-, both allowed -> keep
    #   col 2: G/G           -> keep
    #   col 3: C/n           -> normalizes to C/N, 'N' not allowed -> DROP
    #   col 4: G/g           -> normalizes to G/G -> keep (lowercase ACGU OK)
    #   col 5: T/T           -> keep
    stk = _write_stk(
        tmp_path,
        {
            "seq1": "AAGCGT",
            "seq2": "A.GngT",
        },
        name="synthetic_dot_lower.stk",
    )
    out_path, kept_cols = stockholm_to_fasta(stk, out_path=tmp_path / "out.fa")
    # Only col 3 (with 'n' -> 'N') is dropped.
    assert list(kept_cols) == [0, 1, 2, 4, 5]
    seqs = parse_aligned_fasta(out_path)
    joined = "".join(seqs)
    assert "." not in joined  # `.` was normalized to `-` then kept
    assert "N" not in joined  # `N` column was dropped wholesale
    assert "n" not in joined  # ditto raw
    assert set(joined).issubset({"A", "C", "G", "U", "T", "-"})


def test_stockholm_to_fasta_synthetic_strips_N_and_tilde(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta
    from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta

    # 5 cols. Col 1 has 'N' in row 1 (drop). Col 3 has '~' in row 2 (drop).
    stk = _write_stk(
        tmp_path,
        {
            "seq1": "ANGCG",
            "seq2": "ACG~G",
        },
        name="synthetic_n_tilde.stk",
    )
    out_path, kept_cols = stockholm_to_fasta(stk, out_path=tmp_path / "out.fa")
    assert list(kept_cols) == [0, 2, 4]
    seqs = parse_aligned_fasta(out_path)
    joined = "".join(seqs)
    assert "N" not in joined
    assert "~" not in joined
    assert set(joined).issubset({"A", "C", "G", "U", "T", "-"})


def test_stockholm_to_fasta_writes_to_out_path(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta

    stk = _write_stk(
        tmp_path,
        {"a": "ACGU", "b": "ACGU", "c": "AAGU"},
        name="explicit_out.stk",
    )
    explicit = tmp_path / "subdir" / "named.fa"
    explicit.parent.mkdir()
    out_path, _ = stockholm_to_fasta(stk, out_path=explicit)
    assert out_path == explicit
    assert explicit.exists()
    # Default sibling location must NOT have been written.
    sibling_default = stk.with_suffix(".fasta")
    assert not sibling_default.exists()
    # FASTA header count == sequence count (3).
    text = explicit.read_text()
    assert text.count(">") == 3


def test_stockholm_to_fasta_default_out_path_is_sibling_fasta(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta

    stk = _write_stk(
        tmp_path,
        {"a": "ACGU", "b": "AAGU"},
        name="default_out.stk",
    )
    out_path, _ = stockholm_to_fasta(stk, out_path=None)
    expected = stk.with_suffix(".fasta")
    assert out_path == expected
    assert expected.exists()


def test_stockholm_to_fasta_crashes_on_no_sequences(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta

    empty_stk = tmp_path / "empty.stk"
    empty_stk.write_text("# STOCKHOLM 1.0\n//\n")
    with pytest.raises(ValueError) as exc_info:
        stockholm_to_fasta(empty_stk, out_path=tmp_path / "out.fa")
    assert "no sequences" in str(exc_info.value)


def test_stockholm_to_fasta_rejects_malformed_body_line_with_path_and_line_number(tmp_path):
    from nucleicbert.coevolution.download import stockholm_to_fasta

    bad_stk = tmp_path / "malformed.stk"
    bad_stk.write_text(
        "# STOCKHOLM 1.0\n"
        "seq1    ACGU\n"
        "broken body line\n"
        "//\n"
    )

    with pytest.raises(ValueError) as exc_info:
        stockholm_to_fasta(bad_stk, out_path=tmp_path / "out.fa")

    msg = str(exc_info.value)
    assert str(bad_stk) in msg or bad_stk.name in msg
    assert "line 3" in msg
    assert "expected 2 fields" in msg


# ---------------------------------------------------------------------------
# parse_ss_cons tests
# ---------------------------------------------------------------------------


def _raw_ss_length(stk_path: Path) -> int:
    """Helper: sum the lengths of all `#=GC SS_cons` lines (raw alignment width)."""
    total = 0
    for ln in stk_path.read_text().splitlines():
        if ln.startswith("#=GC SS_cons"):
            total += len("".join(ln.split()[2:]))
    return total


def test_parse_ss_cons_real_RF00005_returns_nonempty_list():
    from nucleicbert.coevolution.download import parse_ss_cons

    pairs = parse_ss_cons(_RF00005_FIXTURE)
    assert isinstance(pairs, list)
    assert len(pairs) > 0
    for p in pairs:
        assert isinstance(p, tuple) and len(p) == 2
        i, j = p
        assert isinstance(i, int) and isinstance(j, int)


def test_parse_ss_cons_real_RF00005_raw_pairs_in_bounds():
    from nucleicbert.coevolution.download import parse_ss_cons

    pairs = parse_ss_cons(_RF00005_FIXTURE)
    L_raw = _raw_ss_length(_RF00005_FIXTURE)
    assert L_raw > 0
    for i, j in pairs:
        assert 0 <= i < j < L_raw, f"pair ({i}, {j}) out of bounds for L_raw={L_raw}"


def test_parse_ss_cons_real_RF00005_with_kept_cols_remaps(tmp_path):
    from nucleicbert.coevolution.download import parse_ss_cons, stockholm_to_fasta

    _, kept_cols = stockholm_to_fasta(_RF00005_FIXTURE, out_path=tmp_path / "out.fa")
    pairs = parse_ss_cons(_RF00005_FIXTURE, kept_cols)
    L_kept = len(kept_cols)
    assert L_kept > 0
    # All remapped pairs must be 0-indexed into the post-strip alignment.
    for i, j in pairs:
        assert 0 <= i < j < L_kept, f"pair ({i}, {j}) out of bounds for L_kept={L_kept}"


def test_parse_ss_cons_real_RF00005_dropped_contacts_logged_to_stderr(tmp_path, capsys):
    from nucleicbert.coevolution.download import parse_ss_cons, stockholm_to_fasta

    _, kept_cols = stockholm_to_fasta(_RF00005_FIXTURE, out_path=tmp_path / "out.fa")
    raw_pairs = parse_ss_cons(_RF00005_FIXTURE)
    capsys.readouterr()  # clear any previous output
    remapped_pairs = parse_ss_cons(_RF00005_FIXTURE, kept_cols)
    captured = capsys.readouterr()
    # If any pairs were dropped, stderr must carry the aggregate notice.
    if len(remapped_pairs) < len(raw_pairs):
        assert "parse_ss_cons: dropped" in captured.err
        # Some integer must appear in the message.
        n_dropped = len(raw_pairs) - len(remapped_pairs)
        assert str(n_dropped) in captured.err
    else:
        # If somehow nothing was dropped (unlikely for RF00005), no warning expected.
        assert "dropped" not in captured.err


def test_parse_ss_cons_synthetic_matches_all_four_bracket_types(tmp_path):
    from nucleicbert.coevolution.download import parse_ss_cons

    # 16 columns. Each opener immediately followed by `.` then a closer
    # for the SAME bracket type — not nested across types but still gives
    # one pair per bracket family.
    #   col 0:  '('  open round
    #   col 1:  '.'
    #   col 2:  ')'  close round  -> pair (0, 2)
    #   col 3:  '['  open square
    #   col 4:  '.'
    #   col 5:  ']'  close square -> pair (3, 5)
    #   col 6:  '{'  open curly
    #   col 7:  '.'
    #   col 8:  '}'  close curly  -> pair (6, 8)
    #   col 9:  '<'  open angle
    #   col 10: '.'
    #   col 11: '>'  close angle  -> pair (9, 11)
    ss_line = "(.)[.]{.}<.>"
    # Pad sequences to the same length as ss_line so Stockholm parses cleanly.
    L = len(ss_line)
    seq = "A" * L
    stk = _write_stk(
        tmp_path,
        {"a": seq, "b": seq},
        ss_cons=ss_line,
        name="four_brackets.stk",
    )
    pairs = parse_ss_cons(stk)
    assert sorted(pairs) == [(0, 2), (3, 5), (6, 8), (9, 11)]


def test_parse_ss_cons_synthetic_unmatched_closer_raises(tmp_path):
    from nucleicbert.coevolution.download import parse_ss_cons

    ss_line = ")..."
    seq = "A" * len(ss_line)
    stk = _write_stk(
        tmp_path,
        {"a": seq, "b": seq},
        ss_cons=ss_line,
        name="bad_closer.stk",
    )
    with pytest.raises(ValueError) as exc_info:
        parse_ss_cons(stk)
    msg = str(exc_info.value)
    # Offending column index is 0.
    assert "0" in msg


def test_parse_ss_cons_synthetic_unmatched_opener_raises(tmp_path):
    from nucleicbert.coevolution.download import parse_ss_cons

    ss_line = "(..."  # opener at col 0, never closed
    seq = "A" * len(ss_line)
    stk = _write_stk(
        tmp_path,
        {"a": seq, "b": seq},
        ss_cons=ss_line,
        name="bad_opener.stk",
    )
    with pytest.raises(ValueError) as exc_info:
        parse_ss_cons(stk)
    msg = str(exc_info.value)
    # Should identify the unmatched opener column.
    assert "0" in msg


def test_parse_ss_cons_synthetic_skips_wuss_pseudoknot_letters(tmp_path):
    from nucleicbert.coevolution.download import parse_ss_cons

    # WUSS pseudoknots: matched LETTER pairs (Aa, Bb): skipped, no error.
    ss_line = "Aa.Bb"
    seq = "A" * len(ss_line)
    stk = _write_stk(
        tmp_path,
        {"a": seq, "b": seq},
        ss_cons=ss_line,
        name="wuss_pseudoknot.stk",
    )
    pairs = parse_ss_cons(stk)
    assert pairs == []


def test_parse_ss_cons_synthetic_skips_dots_commas_dashes_colons(tmp_path):
    from nucleicbert.coevolution.download import parse_ss_cons

    ss_line = ".,_-:"
    seq = "A" * len(ss_line)
    stk = _write_stk(
        tmp_path,
        {"a": seq, "b": seq},
        ss_cons=ss_line,
        name="ss_only_punct.stk",
    )
    pairs = parse_ss_cons(stk)
    assert pairs == []


def test_parse_ss_cons_concatenates_multiple_SS_cons_lines(tmp_path):
    from nucleicbert.coevolution.download import parse_ss_cons

    # Hand-craft a Stockholm with TWO #=GC SS_cons lines — Rfam wraps long
    # alignments across blocks. The opener is in line 1, closer in line 2;
    # parser must concatenate them into one consensus and yield one pair.
    stk = tmp_path / "two_ss_lines.stk"
    stk.write_text(
        "# STOCKHOLM 1.0\n"
        "a    AAAA\n"
        "#=GC SS_cons    ((..\n"
        "a    AAAA\n"
        "#=GC SS_cons    ..))\n"
        "//\n"
    )
    pairs = parse_ss_cons(stk)
    # Concatenated SS_cons = "((....))" -> pairs (0,7) and (1,6).
    assert sorted(pairs) == [(0, 7), (1, 6)]


def test_parse_ss_cons_with_kept_cols_none_matches_raw_output():
    """kept_cols=None branch returns raw Stockholm coordinates."""
    from nucleicbert.coevolution.download import parse_ss_cons

    pairs_explicit_none = parse_ss_cons(_RF00005_FIXTURE, kept_cols=None)
    pairs_default = parse_ss_cons(_RF00005_FIXTURE)
    assert pairs_explicit_none == pairs_default
    # Coordinates use raw column space (i.e. < L_raw, possibly >= L_kept).
    L_raw = _raw_ss_length(_RF00005_FIXTURE)
    for i, j in pairs_explicit_none:
        assert j < L_raw


def test_parse_ss_cons_output_format_matches_run_msa_visualization_contracts(tmp_path):
    """End-to-end byte-compat round-trip with _parse_contacts.

    ``_parse_contacts`` lives in ``nucleicbert.coevolution.pipeline``.
    """
    from nucleicbert.coevolution.download import parse_ss_cons, stockholm_to_fasta
    from nucleicbert.coevolution.pipeline import _parse_contacts

    _, kept_cols = stockholm_to_fasta(_RF00005_FIXTURE, out_path=tmp_path / "out.fa")
    pairs = parse_ss_cons(_RF00005_FIXTURE, kept_cols)
    assert len(pairs) > 0  # required by _parse_contacts (it raises on empty)

    tsv = tmp_path / "contacts.tsv"
    tsv.write_text("".join(f"{i}\t{j}\n" for (i, j) in pairs))

    arr = _parse_contacts(str(tsv))
    assert arr.shape == (len(pairs), 2)
    # Row order must match the pairs as emitted (no (j, i) mirror).
    for k, (i, j) in enumerate(pairs):
        assert int(arr[k, 0]) == i
        assert int(arr[k, 1]) == j


# ---------------------------------------------------------------------------
# End-to-end smoke test for the fetch -> convert -> parse chain
# ---------------------------------------------------------------------------


def test_end_to_end_smoke_fetch_convert_parse_tsv(tmp_path, monkeypatch, capsys):
    """Full chain: mocked fetch_rfam_msa -> stockholm_to_fasta -> parse_ss_cons
    -> write contacts TSV -> consume via nucleicbert.coevolution.pipeline._parse_contacts.

    Exercises idempotent fetch, Stockholm -> FASTA round-trip, and
    SS_cons -> contacts TSV in a single composed flow on the real RF00005 fixture (HTTP mocked).
    """
    import sys as _sys

    from nucleicbert.coevolution import (
        fetch_rfam_msa,
        parse_aligned_fasta,
        parse_ss_cons,
        stockholm_to_fasta,
    )

    # --- 1. Monkeypatch urlopen to return the fixture bytes; track call count. ---
    fixture_bytes = _RF00005_FIXTURE.read_bytes()
    call_log: list[str] = []

    def fake_urlopen(url, timeout=None):
        call_log.append(url)
        return _FakeResponse(fixture_bytes)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)

    # --- 2. Monkeypatch time.sleep to a no-op (avoids the 1.0s inter-request pause). ---
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    # --- 3. fetch_rfam_msa: HTTP path (urlopen called once, file materialized). ---
    stk_path = fetch_rfam_msa("RF00005", tmp_path, msa_type="seed")
    assert stk_path.exists()
    assert stk_path == tmp_path / "RF00005" / "alignment.stk"
    assert len(call_log) == 1  # exactly one HTTP request

    # --- 4. stockholm_to_fasta: ACGUT- alphabet, equal-length, kept_cols int array. ---
    fasta_path, kept_cols = stockholm_to_fasta(
        stk_path, out_path=tmp_path / "RF00005" / "alignment.fasta"
    )
    assert fasta_path.exists()
    seqs = parse_aligned_fasta(fasta_path)
    assert len(seqs) > 0
    assert set("".join(seqs)).issubset({"A", "C", "G", "U", "T", "-"})
    assert len({len(s) for s in seqs}) == 1
    (only_len,) = {len(s) for s in seqs}
    assert only_len == len(kept_cols)

    # --- 5. parse_ss_cons: nonempty, in-bounds (i, j) tuples. ---
    pairs = parse_ss_cons(stk_path, kept_cols)
    assert len(pairs) > 0, "RF00005 SS_cons must yield at least one base pair"
    L_kept = len(kept_cols)
    for i, j in pairs:
        assert 0 <= i < j < L_kept, (
            f"pair ({i}, {j}) out of bounds for L_kept={L_kept}"
        )

    # --- 6. Write contacts TSV in the format expected by _parse_contacts. ---
    tsv_path = tmp_path / "RF00005" / "contacts.tsv"
    tsv_path.write_text("".join(f"{i}\t{j}\n" for (i, j) in pairs))

    # --- 7. Round-trip through _parse_contacts. ---
    from nucleicbert.coevolution.pipeline import _parse_contacts

    arr = _parse_contacts(str(tsv_path))
    assert arr.shape == (len(pairs), 2)
    for k, (i, j) in enumerate(pairs):
        assert int(arr[k, 0]) == i
        assert int(arr[k, 1]) == j

    # --- 8. Idempotency: second fetch must NOT call urlopen, must log skip. ---
    capsys.readouterr()  # clear earlier output
    returned = fetch_rfam_msa("RF00005", tmp_path)
    assert returned == stk_path
    assert len(call_log) == 1  # still one — no second urlopen call
    captured = capsys.readouterr()
    assert "skip" in captured.err.lower()
    assert "RF00005" in captured.err
