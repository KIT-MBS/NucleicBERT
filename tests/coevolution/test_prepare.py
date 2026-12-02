"""Tests for nucleicbert.coevolution.prepare.

Covers the min_seqs failure path, the column-wise gap filter and
max_sequences cap, the atomic .tmp.fa temp-rename, empty input, zero
surviving columns, count-based thresholds, post-cap wording in error
messages, and tmp cleanup on rename failure.

All tests are deterministic: synthetic FASTAs via `_write_fasta`, no network,
no model.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta
from nucleicbert.coevolution.msa_baselines import MSABaselines
from nucleicbert.coevolution.prepare import (
    compute_metadata,
    filter_msa,
    validate_aligned_fasta,
    write_metadata,
)
# Import stockholm_to_fasta from the TOP-LEVEL package (not from the
# download submodule) so the round-trip test exercises the public export
# alongside the 4 prepare.py exports.
from nucleicbert.coevolution import stockholm_to_fasta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_fasta(path: Path, seqs: list[str]) -> None:
    """Write sequences as >seq0 / >seq1 / ... into `path` (parents auto-created)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for i, s in enumerate(seqs):
            f.write(f">seq{i}\n{s}\n")


# ---------------------------------------------------------------------------
# min_seqs failure path
# ---------------------------------------------------------------------------


def test_filter_min_seqs_raises(tmp_path):
    """5-seq synthetic FASTA at RF99999/alignment.fasta must crash loudly.

    Message must name the family, the count and the threshold AND include
    the post-cap wording. No target and no .tmp.fa file may exist after the
    exception.
    """
    tiny = tmp_path / "RF99999" / "alignment.fasta"
    _write_fasta(tiny, ["ACGU", "ACGU", "ACGU", "ACGU", "ACGU"])

    with pytest.raises(ValueError, match=r"RF99999.*5 sequences.*min_seqs=50") as exc_info:
        filter_msa(tiny, min_seqs=50)

    # The diagnostic distinguishes raw vs post-cap/post-filter count.
    assert "after cap" in str(exc_info.value)

    # On failure: no partial target and no orphan .tmp.fa file.
    family_dir = tiny.parent
    assert not (family_dir / "alignment.filtered.fasta").exists()
    assert list(family_dir.glob("*.tmp.fa")) == []


# ---------------------------------------------------------------------------
# Empty-input guard
# ---------------------------------------------------------------------------


def test_filter_msa_empty_input(tmp_path):
    """Headers-only FASTA must raise a NAMED ValueError — never IndexError.

    Constructs a file with only header lines (no sequence content) so the
    parser returns an empty list. The guard MUST fire with the family name
    and the observed count 0.
    """
    empty = tmp_path / "RF_EMPTY" / "alignment.fasta"
    empty.parent.mkdir(parents=True, exist_ok=True)
    # Headers only, no sequence body. parse_aligned_fasta treats this as
    # zero sequences and raises its own ValueError; either branch is fine
    # as long as the family name and count 0 surface.
    empty.write_text(">s1\n>s2\n")

    with pytest.raises(ValueError, match=r"RF_EMPTY") as exc_info:
        filter_msa(empty, min_seqs=50)

    # The observed count "0" must appear.
    assert "0" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Zero surviving columns
# ---------------------------------------------------------------------------


def test_filter_msa_zero_surviving_columns(tmp_path):
    """Every column has gap_frac >= max_gap_frac → zero columns kept → crash."""
    fa = tmp_path / "RF_ALLGAP" / "alignment.fasta"
    # N=2, both "--" → column 0 gap_frac=1.0, column 1 gap_frac=1.0.
    # With max_gap_frac=0.5 (strict <), both columns fail.
    _write_fasta(fa, ["--", "--"])

    with pytest.raises(ValueError) as exc_info:
        filter_msa(fa, min_seqs=1, max_gap_frac=0.5, max_sequences=500)

    msg = str(exc_info.value)
    # Message names both the zero-column condition and the threshold.
    assert "zero columns" in msg or "no columns" in msg
    assert "0.5" in msg

    # No output file and no orphan .tmp.fa after the exception.
    family_dir = fa.parent
    assert not (family_dir / "alignment.filtered.fasta").exists()
    assert list(family_dir.glob("*.tmp.fa")) == []


# ---------------------------------------------------------------------------
# Happy path + default out_path
# ---------------------------------------------------------------------------


def test_filter_msa_returns_path(tmp_path):
    """60-seq synthetic FASTA passes all filters; output lands at the default path."""
    fa = tmp_path / "RF00099" / "alignment.fasta"
    _write_fasta(fa, ["ACGU-" * 4] * 60)  # each length 20

    out, _keep = filter_msa(fa, min_seqs=50, max_gap_frac=0.5, max_sequences=500)

    assert out == tmp_path / "RF00099" / "alignment.filtered.fasta"
    assert out.exists()
    out_seqs = parse_aligned_fasta(out)
    assert len(out_seqs) == 60
    # Equal-length invariant.
    assert len({len(s) for s in out_seqs}) == 1


# ---------------------------------------------------------------------------
# min_seqs off-by-one boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_seqs,should_raise",
    [
        (49, True),   # min_seqs - 1 → raises
        (50, False),  # min_seqs     → passes
        (51, False),  # min_seqs + 1 → passes
    ],
)
def test_filter_msa_min_seqs_boundary(tmp_path, n_seqs, should_raise):
    """N_final relative to min_seqs: -1 raises, =min passes, +1 passes."""
    fa = tmp_path / f"RF_N{n_seqs}" / "alignment.fasta"
    _write_fasta(fa, ["ACGU"] * n_seqs)  # no gaps → no columns dropped

    if should_raise:
        with pytest.raises(ValueError):
            filter_msa(fa, min_seqs=50, max_gap_frac=0.5, max_sequences=500)
    else:
        out, _keep = filter_msa(fa, min_seqs=50, max_gap_frac=0.5, max_sequences=500)
        assert out.exists()
        assert len(parse_aligned_fasta(out)) == n_seqs


# ---------------------------------------------------------------------------
# Column-wise gap filter (matrix-wide, not per-sequence)
# ---------------------------------------------------------------------------


def test_filter_msa_column_wise_gap_filter(tmp_path):
    """One all-gap column (index 2) is removed from every row."""
    fa = tmp_path / "RF_COLGAP" / "alignment.fasta"
    # Length-5 sequences; column 2 is '-' for all 60 rows (gap_frac=1.0).
    _write_fasta(fa, ["AC-GU"] * 60)

    out, keep = filter_msa(fa, min_seqs=50, max_gap_frac=0.5, max_sequences=500)

    # Keep mask aligned to the 5 raw columns with col 2 (all-gap) dropped.
    assert keep.tolist() == [True, True, False, True, True]

    out_seqs = parse_aligned_fasta(out)
    # Column 2 removed → length 4 everywhere.
    assert all(len(s) == 4 for s in out_seqs)
    # Equal-length invariant.
    assert len({len(s) for s in out_seqs}) == 1
    # Allowed alphabet, and no residual '-' at the previously-gapped position
    # (after removal the character set of the "kept middle" positions contains
    # only ACGU since we never injected gaps elsewhere).
    allowed = set("ACGUT-")
    joined = "".join(out_seqs)
    assert set(joined) <= allowed
    # Position 2 in the OUTPUT maps to column 3 of the input ('G'): no '-'.
    assert all(s[2] == "G" for s in out_seqs)


# ---------------------------------------------------------------------------
# Strict < threshold (count-based, not 0.499/0.501)
# ---------------------------------------------------------------------------


def test_filter_msa_gap_threshold_boundaries(tmp_path):
    """Strict `<` with realizable count-based boundaries."""
    # --- Sub-case A: N=4 with gap counts [0, 3, 2, 1, 0] at max_gap_frac=0.5 ---
    fa_a = tmp_path / "RF_A" / "alignment.fasta"
    _write_fasta(fa_a, [
        "AAAAA",  # seq0: 0 gaps per column contribution
        "A-AAA",  # seq1: 1 gap at col 1
        "A--AA",  # seq2: 1 gap at col 1, 1 at col 2
        "A---A",  # seq3: 1 gap at col 1, 1 at col 2, 1 at col 3
    ])
    # Column gap counts:
    #   col0: 'A','A','A','A' → 0 gaps
    #   col1: 'A','-','-','-' → 3 gaps
    #   col2: 'A','A','-','-' → 2 gaps
    #   col3: 'A','A','A','-' → 1 gap
    #   col4: 'A','A','A','A' → 0 gaps
    # Fractions: [0.0, 0.75, 0.5, 0.25, 0.0]. Strict < 0.5 keeps {0, 3, 4}.

    out_a, keep_a = filter_msa(fa_a, min_seqs=1, max_gap_frac=0.5, max_sequences=500)
    # Fractions [0.0, 0.75, 0.5, 0.25, 0.0] → strict < 0.5 keeps {0, 3, 4}.
    assert keep_a.tolist() == [True, False, False, True, True]
    out_a_seqs = parse_aligned_fasta(out_a)
    assert all(len(s) == 3 for s in out_a_seqs)
    # Kept columns {0, 3, 4} → expected per-seq strings:
    #   seq0 "AAAAA" → "AAA"
    #   seq1 "A-AAA" → "AAA"
    #   seq2 "A--AA" → "AAA"
    #   seq3 "A---A" → "A-A"
    assert out_a_seqs == ["AAA", "AAA", "AAA", "A-A"]

    # --- Sub-case B: N=2 with fractions [0.0, 0.5, 1.0] at max_gap_frac=0.5 ---
    # seq0 "AAA", seq1 "A--" → col0 gaps=0, col1 gaps=1, col2 gaps=1.
    # Fractions [0/2, 1/2, 2/2] = [0.0, 0.5, 1.0]. Strict < 0.5 keeps {0}.
    fa_b = tmp_path / "RF_B" / "alignment.fasta"
    _write_fasta(fa_b, ["AAA", "A--"])
    out_b, _keep_b = filter_msa(fa_b, min_seqs=1, max_gap_frac=0.5, max_sequences=500)
    out_b_seqs = parse_aligned_fasta(out_b)
    assert out_b_seqs == ["A", "A"]

    # --- Sub-case C: max_gap_frac=1.0 drops only all-gap columns ---
    # Reuse fa_a. Fractions [0.0, 0.75, 0.5, 0.25, 0.0]. Strict < 1.0 keeps all.
    # Now add a truly-all-gap column to confirm 1.0 drops it. Build a fresh fixture.
    fa_c = tmp_path / "RF_C" / "alignment.fasta"
    _write_fasta(fa_c, [
        "A-A",
        "A-A",
        "A-A",
        "A-A",
    ])
    # col0: 0/4 = 0.0, col1: 4/4 = 1.0, col2: 0/4 = 0.0.
    # Strict < 1.0 drops col1.
    out_c, _keep_c = filter_msa(fa_c, min_seqs=1, max_gap_frac=1.0, max_sequences=500)
    out_c_seqs = parse_aligned_fasta(out_c)
    assert out_c_seqs == ["AA", "AA", "AA", "AA"]


# ---------------------------------------------------------------------------
# max_sequences cap — deterministic first-N slice
# ---------------------------------------------------------------------------


def test_filter_msa_max_sequences_cap(tmp_path):
    """N=501 input + max_sequences=500 → exactly the first 500 sequences survive."""
    fa = tmp_path / "RF_CAP" / "alignment.fasta"
    # 501 sequences, each unique by one character varying at position 0 so we
    # can verify the FIRST 500 survive (deterministic first-N slice).
    # Use sequences like "A___", "C___", "G___", "U___" cycled — but we need
    # at least 501 distinguishable rows. Use a left-padded counter encoded into
    # the body: "ACGU" is length 4, so we just reuse "ACGU" but mark the i-th
    # row's original index in a side check via the FASTA header text.
    seqs = ["ACGU"] * 501
    _write_fasta(fa, seqs)

    out, _keep = filter_msa(fa, min_seqs=50, max_gap_frac=0.5, max_sequences=500)
    out_seqs = parse_aligned_fasta(out)
    assert len(out_seqs) == 500

    # Deterministic first-N: sequences are identical here, but the FIRST one
    # and the 500th (index 499) should equal the input's first and 500th rows.
    # (Stronger test would require distinguishable bodies; since we rewrite
    # headers as >seq0..>seq{N-1} we check the body matches the input slice.)
    assert out_seqs[0] == seqs[0]
    assert out_seqs[499] == seqs[499]


# ---------------------------------------------------------------------------
# Atomic temp-rename invariant
# ---------------------------------------------------------------------------


def test_filter_msa_atomic_write(tmp_path):
    """Target exists and is non-empty; no .tmp.fa remnant; second call overwrites."""
    fa = tmp_path / "RF_ATOMIC" / "alignment.fasta"
    _write_fasta(fa, ["ACGU"] * 60)

    out, _keep = filter_msa(fa, min_seqs=50, max_gap_frac=0.5, max_sequences=500)
    assert out.exists()
    body = out.read_bytes()
    assert len(body) > 0
    assert b">" in body
    assert list(out.parent.glob("*.tmp.fa")) == []

    # Re-invocation with different params always overwrites.
    out2, _keep2 = filter_msa(fa, min_seqs=50, max_gap_frac=0.75, max_sequences=500)
    assert out2 == out
    assert out2.exists()
    assert list(out2.parent.glob("*.tmp.fa")) == []


# ---------------------------------------------------------------------------
# Tmp file cleaned when rename raises
# ---------------------------------------------------------------------------


def test_tmp_file_cleaned_on_failure(tmp_path, monkeypatch):
    """If Path.replace raises, the .tmp.fa sibling must be removed before the exception propagates."""
    fa = tmp_path / "RF_TMPFAIL" / "alignment.fasta"
    _write_fasta(fa, ["ACGU"] * 60)

    # Preserve the real replace so we can still test `_write_fasta`'s own writes.
    real_replace = Path.replace

    def _boom(self, target):
        # Only sabotage the rename inside the family dir — leave test fixture
        # writes alone.
        if str(self).endswith(".tmp.fa"):
            raise OSError("simulated rename failure")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", _boom)

    with pytest.raises(OSError, match="simulated rename failure"):
        filter_msa(fa, min_seqs=50, max_gap_frac=0.5, max_sequences=500)

    # Critical: no orphan .tmp.fa after the exception.
    assert list(fa.parent.glob("*.tmp.fa")) == []


# ------ validate_aligned_fasta ------
#
# Validator wraps parse_aligned_fasta (fasta_utils) with a richer diagnostic on
# the unequal-length failure path and an optional min_seqs gate. Does NOT
# re-check the alphabet (stockholm_to_fasta already enforces {A,C,G,U,T,-}).
# Returns None on success (POSIX "no news is good news").


def test_validate_valid_file_returns_none(tmp_path):
    """Happy path: equal-length valid FASTA → returns None."""
    fa = tmp_path / "RF_VALID" / "alignment.fasta"
    _write_fasta(fa, ["ACGU", "ACGA", "AC-U"])

    result = validate_aligned_fasta(fa)

    assert result is None


def test_validate_unequal_lengths_diagnostic(tmp_path):
    """Histogram: unequal-length FASTA → ValueError naming path + per-length counts."""
    fa = tmp_path / "RF_UNEQ" / "alignment.fasta"
    # 2 seqs of length 4 + 3 seqs of length 5.
    _write_fasta(fa, ["ACGU", "CGUA", "ACGUA", "CGUAC", "AACGU"])

    with pytest.raises(ValueError) as exc_info:
        validate_aligned_fasta(fa)

    msg = str(exc_info.value)
    # Function-name prefix.
    assert "validate_aligned_fasta" in msg
    # Path must appear somewhere in the error (either full str or the basename).
    assert str(fa) in msg or fa.name in msg
    # Both observed lengths present.
    assert "4" in msg and "5" in msg
    # Per-length count format "{length}: {count}".
    assert re.search(r"4:\s*2", msg) is not None
    assert re.search(r"5:\s*3", msg) is not None


def test_validate_unequal_lengths_3_groups(tmp_path):
    """Histogram 3-group: lengths 3/4/5 with counts 1/2/3."""
    fa = tmp_path / "RF_3GRP" / "alignment.fasta"
    # 1 seq of length 3, 2 of length 4, 3 of length 5.
    _write_fasta(
        fa,
        [
            "ACG",            # length 3, count 1
            "ACGU", "CGUA",   # length 4, count 2
            "ACGUA", "CGUAC", "AACGU",  # length 5, count 3
        ],
    )

    with pytest.raises(ValueError) as exc_info:
        validate_aligned_fasta(fa)

    msg = str(exc_info.value)
    assert re.search(r"3:\s*1", msg) is not None
    assert re.search(r"4:\s*2", msg) is not None
    assert re.search(r"5:\s*3", msg) is not None


def test_validate_empty_file_raises(tmp_path):
    """Non-empty check: truly empty FASTA → parse_aligned_fasta's
    'contained no sequences' ValueError propagates unchanged.
    """
    empty = tmp_path / "RF_EMPTY_VAL" / "alignment.fasta"
    empty.parent.mkdir(parents=True, exist_ok=True)
    empty.write_text("")  # truly empty file

    with pytest.raises(ValueError, match="contained no sequences"):
        validate_aligned_fasta(empty)


def test_validate_min_seqs_boundary(tmp_path):
    """Off-by-one: min_seqs at boundary / above / below."""
    fa = tmp_path / "RF_N49" / "alignment.fasta"
    _write_fasta(fa, ["ACGU"] * 49)  # 49 equal-length sequences

    # At boundary: min_seqs=49 with N=49 → passes.
    assert validate_aligned_fasta(fa, min_seqs=49) is None

    # Above: min_seqs=50 with N=49 → raises; message mentions path, count, threshold.
    with pytest.raises(ValueError) as exc_info:
        validate_aligned_fasta(fa, min_seqs=50)
    msg = str(exc_info.value)
    assert str(fa) in msg or fa.name in msg
    assert "49" in msg
    assert "min_seqs=50" in msg

    # Below: min_seqs=48 with N=49 → passes.
    assert validate_aligned_fasta(fa, min_seqs=48) is None


def test_validate_min_seqs_none_skips_count_check(tmp_path):
    """Optional min_seqs: min_seqs=None → no count check triggered."""
    fa = tmp_path / "RF_N5" / "alignment.fasta"
    _write_fasta(fa, ["ACGU"] * 5)

    # Default min_seqs=None → count is 5 but no threshold to fail against.
    assert validate_aligned_fasta(fa) is None


# ------ compute_metadata + write_metadata ------
#
# Metadata tests cover the 6-key authoritative schema, m_eff routed via
# MSABaselines._M_eff, the msa_length + gap_cols_removed == L_raw column
# invariant, the compute_metadata purity invariant, empty-input
# ValueError, adjacency to alignment.filtered.fasta, atomic .tmp.json →
# target rename with tmp cleanup on rename failure, overwrite semantics,
# and a full filter_msa → compute_metadata → write_metadata round trip.


def test_metadata_schema_and_values(tmp_path):
    """Authoritative schema: exactly the 6 top-level keys with expected values."""
    raw_path = tmp_path / "RF00099" / "alignment.fasta"
    # L_raw=6, column 2 (0-indexed) is all '-' in every row. Other columns use
    # only the allowed ACGU alphabet so MSABaselines accepts the filtered FASTA.
    _write_fasta(raw_path, ["AC-GUA"] * 60)

    filtered_path, _keep = filter_msa(
        raw_path, min_seqs=50, max_gap_frac=0.5, max_sequences=500
    )

    meta = compute_metadata(
        raw_path,
        filtered_path,
        filters={"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
    )

    # Exact 6-key schema (not subset).
    assert isinstance(meta, dict)
    assert set(meta.keys()) == {
        "n_seqs_raw",
        "n_seqs_filtered",
        "msa_length",
        "gap_cols_removed",
        "m_eff",
        "filters",
    }

    assert meta["n_seqs_raw"] == 60
    assert meta["n_seqs_filtered"] == 60
    # L_raw=6, one all-gap column dropped → msa_length=5, gap_cols_removed=1.
    assert meta["msa_length"] == 5
    assert meta["gap_cols_removed"] == 1

    assert isinstance(meta["m_eff"], float)
    assert meta["m_eff"] > 0.0

    assert meta["filters"] == {
        "min_seqs": 50,
        "max_gap_frac": 0.5,
        "max_sequences": 500,
    }


def test_m_eff_matches_msa_baselines(tmp_path):
    """Drift check: meta['m_eff'] == MSABaselines(filtered)._M_eff EXACTLY."""
    raw_path = tmp_path / "RF_MEFF" / "alignment.fasta"
    _write_fasta(raw_path, ["AC-GUA"] * 60)

    filtered_path, _keep = filter_msa(
        raw_path, min_seqs=50, max_gap_frac=0.5, max_sequences=500
    )

    meta = compute_metadata(
        raw_path,
        filtered_path,
        filters={"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
    )

    baseline = MSABaselines(filtered_path)
    # EXACT equality, not approximate — no pytest.approx.
    assert meta["m_eff"] == baseline._M_eff


def test_metadata_invariant_column_counts(tmp_path):
    """Column invariant: msa_length + gap_cols_removed == L_raw."""
    raw_path = tmp_path / "RF_COLINV" / "alignment.fasta"
    # L_raw=10 with columns 2, 4, 6, 8 all-gap (4 columns). Remaining columns
    # use only ACGU. After filter_msa with max_gap_frac=0.5 (strict <), the
    # 4 all-gap columns drop and the 6 non-gap columns survive.
    template = "A-C-G-U-A-"
    # Sanity check inline: length 10, gap positions 1,3,5,7,9 → 5 gaps per row.
    # That would be 5 dropped columns, not 4. Rebuild so exactly 4 columns are
    # all-gap:
    template = "AC-G-U-A-C"
    # Positions (0-indexed): 0=A, 1=C, 2=-, 3=G, 4=-, 5=U, 6=-, 7=A, 8=-, 9=C.
    # Gap columns: 2, 4, 6, 8 → 4 dropped. Surviving columns: 0,1,3,5,7,9 → 6 kept.
    assert len(template) == 10
    _write_fasta(raw_path, [template] * 60)

    filtered_path, _keep = filter_msa(
        raw_path, min_seqs=50, max_gap_frac=0.5, max_sequences=500
    )

    meta = compute_metadata(
        raw_path,
        filtered_path,
        filters={"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
    )

    assert meta["msa_length"] == 6
    assert meta["gap_cols_removed"] == 4
    # The column-count invariant.
    assert meta["msa_length"] + meta["gap_cols_removed"] == 10


def test_compute_metadata_is_pure_no_file_writes(tmp_path):
    """compute_metadata must NOT write files — no filesystem side effects."""
    raw_path = tmp_path / "RF_PURE" / "alignment.fasta"
    _write_fasta(raw_path, ["AC-GUA"] * 60)

    filtered_path, _keep = filter_msa(
        raw_path, min_seqs=50, max_gap_frac=0.5, max_sequences=500
    )

    before = set(tmp_path.rglob("*"))

    meta = compute_metadata(
        raw_path,
        filtered_path,
        filters={"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
    )

    after = set(tmp_path.rglob("*"))
    # Sanity: compute_metadata did produce a dict.
    assert isinstance(meta, dict)
    # Purity invariant: no new files created.
    assert after == before


def test_compute_metadata_empty_input_raises(tmp_path):
    """Empty FASTA → ValueError, NEVER IndexError from raw_seqs[0]."""
    # --- Sub-case A: empty RAW, valid FILTERED ---
    raw_good = tmp_path / "RF_GOODRAW" / "alignment.fasta"
    _write_fasta(raw_good, ["ACGUA"] * 60)
    filtered_ok, _keep = filter_msa(
        raw_good, min_seqs=50, max_gap_frac=0.5, max_sequences=500
    )

    empty_raw = tmp_path / "RF_EMPTYRAW" / "alignment.fasta"
    empty_raw.parent.mkdir(parents=True, exist_ok=True)
    empty_raw.write_text("")

    with pytest.raises(ValueError) as exc_info_a:
        compute_metadata(
            empty_raw,
            filtered_ok,
            filters={"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
        )
    msg_a = str(exc_info_a.value)
    # Error must name the offending path OR contain "sequences" — diagnostic,
    # not bare "list index out of range".
    assert "sequences" in msg_a.lower() or str(empty_raw) in msg_a or empty_raw.name in msg_a

    # --- Sub-case B: valid RAW, empty FILTERED ---
    raw_path_b = tmp_path / "RF_RAWOK_B" / "alignment.fasta"
    _write_fasta(raw_path_b, ["ACGUA"] * 60)

    empty_filtered = tmp_path / "RF_EMPTYFIL" / "alignment.filtered.fasta"
    empty_filtered.parent.mkdir(parents=True, exist_ok=True)
    empty_filtered.write_text("")

    with pytest.raises(ValueError) as exc_info_b:
        compute_metadata(
            raw_path_b,
            empty_filtered,
            filters={"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
        )
    msg_b = str(exc_info_b.value)
    assert (
        "sequences" in msg_b.lower()
        or str(empty_filtered) in msg_b
        or empty_filtered.name in msg_b
    )


def test_metadata_sits_next_to_filtered_fasta(tmp_path):
    """Adjacency: metadata.json lands in the same family dir as alignment.filtered.fasta."""
    raw_path = tmp_path / "RF_ADJ" / "alignment.fasta"
    _write_fasta(raw_path, ["ACGUA"] * 60)

    # filter_msa writes tmp_path/RF_ADJ/alignment.filtered.fasta by default.
    filtered_path, _keep = filter_msa(
        raw_path, min_seqs=50, max_gap_frac=0.5, max_sequences=500
    )

    meta = compute_metadata(
        raw_path,
        filtered_path,
        filters={"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
    )

    meta_path = write_metadata(meta, tmp_path / "RF_ADJ" / "metadata.json")

    # Adjacency: metadata.json sits in THE SAME family directory as the filtered FASTA.
    assert meta_path.parent == filtered_path.parent
    # Exact filename.
    assert meta_path.name == "metadata.json"

    # All three files coexist in the family directory.
    assert (tmp_path / "RF_ADJ" / "alignment.fasta").exists()
    assert (tmp_path / "RF_ADJ" / "alignment.filtered.fasta").exists()
    assert (tmp_path / "RF_ADJ" / "metadata.json").exists()


def test_write_metadata_atomic_write(tmp_path):
    """Atomic pattern: target present, .tmp.json absent, content == json.dumps(...)."""
    meta = {
        "n_seqs_raw": 60,
        "n_seqs_filtered": 60,
        "msa_length": 5,
        "gap_cols_removed": 1,
        "m_eff": 23.4,
        "filters": {
            "min_seqs": 50,
            "max_gap_frac": 0.5,
            "max_sequences": 500,
        },
    }

    target = tmp_path / "RF00099" / "metadata.json"
    target.parent.mkdir(parents=True, exist_ok=True)

    result_path = write_metadata(meta, target)

    # Returns the target Path.
    assert result_path == target
    assert result_path.exists()
    # Round trip matches the dict written.
    assert json.loads(result_path.read_text()) == meta
    # No sibling .tmp.json remains.
    assert list(result_path.parent.glob("*.tmp.json")) == []
    # Deterministic output (sort_keys + indent=2).
    assert result_path.read_text() == json.dumps(meta, indent=2, sort_keys=True)


def test_write_metadata_overwrites(tmp_path):
    """Re-invocation always overwrites; no skip-if-exists."""
    target = tmp_path / "RF_OVER" / "metadata.json"
    target.parent.mkdir(parents=True, exist_ok=True)

    meta_a = {
        "n_seqs_raw": 60,
        "n_seqs_filtered": 60,
        "msa_length": 5,
        "gap_cols_removed": 1,
        "m_eff": 23.4,
        "filters": {"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
    }
    meta_b = {
        "n_seqs_raw": 100,
        "n_seqs_filtered": 80,
        "msa_length": 10,
        "gap_cols_removed": 2,
        "m_eff": 42.0,
        "filters": {"min_seqs": 30, "max_gap_frac": 0.75, "max_sequences": 1000},
    }

    write_metadata(meta_a, target)
    write_metadata(meta_b, target)

    reread = json.loads(target.read_text())
    assert reread == meta_b
    # No orphan .tmp.json after the second call either.
    assert list(target.parent.glob("*.tmp.json")) == []


def test_write_metadata_tmp_file_cleaned_on_failure(tmp_path, monkeypatch):
    """On rename failure, .tmp.json is removed before re-raise.

    Named with the ``write_metadata_`` prefix to disambiguate from the
    same-intent test for ``filter_msa``'s ``.tmp.fa`` cleanup — both live in
    this file and pytest requires unique function names within a module.
    """
    meta = {
        "n_seqs_raw": 60,
        "n_seqs_filtered": 60,
        "msa_length": 5,
        "gap_cols_removed": 1,
        "m_eff": 23.4,
        "filters": {"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
    }

    target = tmp_path / "RF_FAIL" / "metadata.json"
    target.parent.mkdir(parents=True, exist_ok=True)

    real_replace = Path.replace

    def _boom(self, target_path):
        # Only sabotage the rename from .tmp.json — leave other filesystem ops alone.
        if str(self).endswith(".tmp.json"):
            raise OSError("simulated rename failure")
        return real_replace(self, target_path)

    monkeypatch.setattr(Path, "replace", _boom)

    with pytest.raises(OSError, match="simulated rename failure"):
        write_metadata(meta, target)

    # Critical: no orphan .tmp.json after the exception (crash-loudly + clean FS).
    assert list(target.parent.glob("*.tmp.json")) == []


def test_metadata_json_round_trip(tmp_path):
    """End-to-end: filter_msa → compute_metadata → write_metadata → re-read matches."""
    raw_path = tmp_path / "RF_RT" / "alignment.fasta"
    _write_fasta(raw_path, ["AC-GUA"] * 60)

    filtered_path, _keep = filter_msa(
        raw_path, min_seqs=50, max_gap_frac=0.5, max_sequences=500
    )

    meta = compute_metadata(
        raw_path,
        filtered_path,
        filters={"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
    )

    meta_path = write_metadata(meta, tmp_path / "RF_RT" / "metadata.json")

    reread = json.loads(meta_path.read_text())

    assert set(reread.keys()) == {
        "n_seqs_raw",
        "n_seqs_filtered",
        "msa_length",
        "gap_cols_removed",
        "m_eff",
        "filters",
    }
    assert reread["filters"] == {
        "min_seqs": 50,
        "max_gap_frac": 0.5,
        "max_sequences": 500,
    }
    assert reread["m_eff"] > 0.0


# ------ Round-trip integration + public-exports smoke ------
#
# End-to-end integration on the frozen Rfam fixture (RF00005 seed
# alignment, 954 seqs). Chains stockholm_to_fasta through all four
# prepare.py functions via the TOP-LEVEL package imports to prove that:
#   - __init__.py wiring exposes all 4 prepare.py functions.
#   - The filter, validation and metadata guarantees hold together on real
#     Rfam data (not just synthetic fixtures).
#   - No orphan .tmp.fa / .tmp.json accumulate on the success path.
#   - The 6-key metadata schema is populated with sane values end-to-end.


def test_prepare_round_trip(tmp_path):
    """End-to-end run on the frozen RF00005 fixture.

    Chains stockholm_to_fasta -> filter_msa -> validate_aligned_fasta
    -> compute_metadata -> write_metadata -> JSON re-read. Verifies the 6-key
    schema, the 954 -> 500 cap expectation, m_eff > 0 and <= N_filtered, and
    the absence of any orphan temp files anywhere under tmp_path.
    """
    fixture = Path("tests/fixtures/RF00005.seed.stk")
    # Defensive guard: fail fast if the fixture is gone
    # rather than degrading into a downstream FileNotFoundError.
    assert fixture.exists(), f"Frozen fixture missing: {fixture}"

    # --- Step 1: stockholm -> FASTA. ---
    # stockholm_to_fasta's atomic .part write requires the output dir to exist
    # (stockholm_to_fasta does not create parents — matches every other
    # atomic-write pattern in this codebase: filter_msa and write_metadata
    # also require the family dir to already exist).
    family_dir = tmp_path / "RF00005"
    family_dir.mkdir(parents=True, exist_ok=True)
    fa, kept = stockholm_to_fasta(fixture, family_dir / "alignment.fasta")
    assert fa.exists()
    # stockholm_to_fasta's output IS alignment.fasta — filter_msa must
    # never overwrite this target.
    assert fa == tmp_path / "RF00005" / "alignment.fasta"

    # --- Step 2: filter_msa. ---
    filtered, keep = filter_msa(fa, min_seqs=50, max_gap_frac=0.5, max_sequences=500)
    # Default: sibling of alignment.fasta in the family dir.
    assert filtered == tmp_path / "RF00005" / "alignment.filtered.fasta"
    assert filtered.exists()
    # filter_msa MUST NOT overwrite alignment.fasta.
    assert fa.exists()
    # keep mask is length L_raw with keep.sum() equal to the filtered column count.
    raw_L = len(parse_aligned_fasta(fa)[0])
    filtered_L = len(parse_aligned_fasta(filtered)[0])
    assert keep.shape == (raw_L,)
    assert int(keep.sum()) == filtered_L

    # --- Step 3: validate_aligned_fasta. ---
    # Returns None on success (POSIX "no news is good news").
    assert validate_aligned_fasta(filtered, min_seqs=50) is None

    # --- Step 4: compute_metadata. ---
    meta = compute_metadata(
        fa,
        filtered,
        filters={"min_seqs": 50, "max_gap_frac": 0.5, "max_sequences": 500},
    )

    # --- Step 5: write_metadata. ---
    meta_path = write_metadata(meta, tmp_path / "RF00005" / "metadata.json")
    assert meta_path == tmp_path / "RF00005" / "metadata.json"
    assert meta_path.exists()

    # --- Step 6: re-read and verify the 6-key schema + sane values. ---
    reread = json.loads(meta_path.read_text())

    # Exact schema (not subset).
    assert set(reread.keys()) == {
        "n_seqs_raw",
        "n_seqs_filtered",
        "msa_length",
        "gap_cols_removed",
        "m_eff",
        "filters",
    }

    # RF00005 seed is observed at 954 seqs (soft drift signal). If the Rfam fixture ever gets refrozen with a
    # different count, this assertion will fire as a canary — bump to >= 500
    # only if the refreeze is intentional.
    assert reread["n_seqs_raw"] == 954

    # Capped to 500 by filter_msa's max_sequences.
    assert reread["n_seqs_filtered"] == 500

    # m_eff is at most N_filtered (weights sum to N when all distinct; less
    # when sequences are similar).
    assert reread["m_eff"] > 0.0
    assert reread["m_eff"] <= reread["n_seqs_filtered"]

    # L after column strip is the MSA length; gap_cols_removed is L_raw - L.
    assert reread["msa_length"] > 0
    assert reread["gap_cols_removed"] >= 0

    # Filters echoed verbatim.
    assert reread["filters"] == {
        "min_seqs": 50,
        "max_gap_frac": 0.5,
        "max_sequences": 500,
    }

    # Atomic invariant: no orphan temp files anywhere under tmp_path.
    assert list(tmp_path.rglob("*.tmp.fa")) == []
    assert list(tmp_path.rglob("*.tmp.json")) == []


def test_public_exports():
    """Smoke: all 4 prepare.py functions importable from top-level package + in __all__."""
    # Import from the TOP-LEVEL package (not the submodule).
    from nucleicbert.coevolution import (
        compute_metadata,
        filter_msa,
        validate_aligned_fasta,
        write_metadata,
    )

    assert callable(filter_msa)
    assert callable(validate_aligned_fasta)
    assert callable(compute_metadata)
    assert callable(write_metadata)

    import nucleicbert.coevolution as coev

    for name in (
        "filter_msa",
        "validate_aligned_fasta",
        "compute_metadata",
        "write_metadata",
    ):
        assert name in coev.__all__, f"{name} missing from __all__"
