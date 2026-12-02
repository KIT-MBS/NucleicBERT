"""Fixture smoke tests — one test function per shared fixture.

If any test here fails, downstream tests will lack working fixtures.
Run: pytest tests/test_fixtures.py -x
"""
import torch


def test_tiny_bert_output_shape(tiny_bert):
    """Forward pass on (2, 10) returns logits [2, 10, 25]."""
    x = torch.randint(low=0, high=25, size=(2, 10))
    logits = tiny_bert(x)  # BERT.forward returns logits tensor when output_attentions=False
    assert isinstance(logits, torch.Tensor), f"expected torch.Tensor, got {type(logits)}"
    assert logits.shape == (2, 10, 25), f"expected (2, 10, 25), got {tuple(logits.shape)}"


def test_tiny_tokenizer_encodes(tiny_tokenizer):
    """Tokenizer loads and encodes 'ACGUACGU' without error."""
    ids = tiny_tokenizer.encode("ACGUACGU")
    assert isinstance(ids, list)
    assert len(ids) == 8, f"expected 8 token ids for ACGUACGU, got {len(ids)}: {ids}"
    # Tokenizer vocab_size is 25
    assert tiny_tokenizer.vocab_size == 25


def test_synthetic_sequence_format(synthetic_sequence):
    """RNA string of length 20 in {A, C, G, U}."""
    assert isinstance(synthetic_sequence, str)
    assert len(synthetic_sequence) == 20, f"expected length 20, got {len(synthetic_sequence)}"
    assert set(synthetic_sequence).issubset({"A", "C", "G", "U"}), (
        f"unexpected characters: {set(synthetic_sequence) - {'A','C','G','U'}}"
    )


def test_synthetic_msa_fasta(synthetic_msa_fasta):
    """Valid FASTA with 10 aligned sequences of equal length."""
    assert synthetic_msa_fasta.exists(), f"FASTA file not created at {synthetic_msa_fasta}"
    lines = synthetic_msa_fasta.read_text().splitlines()
    headers = [ln for ln in lines if ln.startswith(">")]
    seqs = [ln for ln in lines if ln and not ln.startswith(">")]
    assert len(headers) == 10, f"expected 10 headers, got {len(headers)}"
    assert len(seqs) == 10, f"expected 10 sequences, got {len(seqs)}"
    seq_lengths = {len(s) for s in seqs}
    assert len(seq_lengths) == 1, f"sequences not aligned (unequal lengths): {seq_lengths}"
    for s in seqs:
        assert set(s).issubset({"A", "C", "G", "U"}), f"non-RNA chars in seq: {set(s) - {'A','C','G','U'}}"
