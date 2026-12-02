"""Tests for parse_aligned_fasta (fasta_utils.py)."""
import pytest

from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta


def test_parse_aligned_fasta_reads_equal_length_uppercase(tmp_path):
    """Two sequences of equal length, mixed case, are returned uppercase."""
    fasta = tmp_path / "ok.fa"
    fasta.write_text(">h1\nACGU\n>h2\ngcau\n")
    result = parse_aligned_fasta(fasta)
    assert result == ["ACGU", "GCAU"]


def test_parse_aligned_fasta_rejects_unequal_lengths(tmp_path):
    """Sequences of differing length raise ValueError with diagnostic message."""
    fasta = tmp_path / "bad_lengths.fa"
    fasta.write_text(">h1\nACGU\n>h2\nACG\n")
    with pytest.raises(ValueError, match="Sequences have different lengths"):
        parse_aligned_fasta(fasta)


def test_parse_aligned_fasta_rejects_empty_file(tmp_path):
    """Empty file raises ValueError with diagnostic message."""
    fasta = tmp_path / "empty.fa"
    fasta.write_text("")
    with pytest.raises(ValueError, match="contained no sequences"):
        parse_aligned_fasta(fasta)


def test_parse_aligned_fasta_missing_file_raises_FileNotFoundError(tmp_path):
    """Nonexistent path propagates FileNotFoundError from open()."""
    missing = tmp_path / "does_not_exist.fa"
    with pytest.raises(FileNotFoundError):
        parse_aligned_fasta(missing)


def test_parse_aligned_fasta_ignores_blank_lines(tmp_path):
    """Blank lines between/within records are skipped; sequences parse normally."""
    fasta = tmp_path / "blanks.fa"
    fasta.write_text(">h1\n\nACGU\n\n>h2\nACGU\n")
    result = parse_aligned_fasta(fasta)
    assert result == ["ACGU", "ACGU"]


def test_parse_aligned_fasta_joins_multiline_sequence(tmp_path):
    """Sequence wrapped over multiple lines is concatenated into a single string."""
    fasta = tmp_path / "multiline.fa"
    fasta.write_text(">h1\nAC\nGU\n>h2\nAC\nGU\n")
    result = parse_aligned_fasta(fasta)
    assert result == ["ACGU", "ACGU"]
