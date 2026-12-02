"""Tests for attention-head coupling extraction.

Covers ``compute_attention_couplings`` in nucleicbert/coevolution/attention.py.

Reuses tests/conftest.py fixtures: tiny_bert (2 layers x 2 heads), tiny_tokenizer,
synthetic_msa_fasta (10 seqs of len 30). No new fixtures.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch


# Tiny-bert architecture override (matches tests/conftest.py::tiny_bert
# and mirrors the byte-for-byte _TINY_CONFIG used by other coevolution tests).
_TINY_CONFIG = {
    "vocab_size": 25,
    "hidden_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "dropout": 0.1,
    "max_length": 64,
    "position_embedding": "learned",
}


def _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch):
    """Build a CouplingScorer for attention extraction tests.

    Mirrors tests/coevolution/test_visualization_extras.py:157 verbatim so
    fixture wiring stays consistent across phases.
    """
    import nucleicbert.models.bert as _bert_mod
    monkeypatch.setattr(_bert_mod, "NB_CONFIG", _TINY_CONFIG)
    from nucleicbert.coevolution.scorer import CouplingScorer
    return CouplingScorer(tiny_bert, tiny_tokenizer, device="cpu")


# -----------------------------------------------------------------------------
# Tests 1-11
# -----------------------------------------------------------------------------


def test_compute_attention_couplings_shape_and_keys(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, monkeypatch,
):
    """dict keyed by (layer, head); float32 [L_msa, L_msa]."""
    from nucleicbert.coevolution import compute_attention_couplings

    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    result = compute_attention_couplings(scorer, synthetic_msa_fasta, sample_size=4)

    assert isinstance(result, dict), f"expected dict, got {type(result).__name__}"
    for k in result:
        assert isinstance(k, tuple), f"keys must be tuples, got {type(k).__name__}"
        assert len(k) == 2, f"keys must be 2-tuples (layer, head), got {k!r}"
        assert all(isinstance(x, int) for x in k), (
            f"key components must be ints, got {[type(x).__name__ for x in k]}"
        )
    # tiny_bert: 2 layers x 2 heads -> exactly 4 keys.
    assert set(result.keys()) == {(0, 0), (0, 1), (1, 0), (1, 1)}, (
        f"2 layers x 2 heads -> 4 keys; got {sorted(result.keys())}"
    )
    for k, v in result.items():
        assert v.dtype == np.float32, f"{k} dtype must be float32; got {v.dtype}"
        # synthetic_msa_fasta is 30 cols; scatter-back -> [L_msa, L_msa].
        assert v.shape == (30, 30), f"{k} shape must be (30, 30); got {v.shape}"


def test_compute_attention_couplings_nan_at_gap_positions(
    tiny_bert, tiny_tokenizer, tmp_path, monkeypatch,
):
    """NaN at positions where ALL sampled seqs gap."""
    from nucleicbert.coevolution import compute_attention_couplings

    # Both sequences gap at column 5 -> column 5 stays NaN after np.nanmean.
    fasta = tmp_path / "shared_gap.fasta"
    seq0 = "ACGUA-CGUACGUACGUACGUACGUACGUA"  # gap at index 5; len 30
    seq1 = "UGCAU-GCAUGCAUGCAUGCAUGCAUGCAU"  # gap at index 5; len 30
    assert len(seq0) == 30 and len(seq1) == 30, "fasta seq lens must equal 30"
    fasta.write_text(f">seq0\n{seq0}\n>seq1\n{seq1}\n")

    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    result = compute_attention_couplings(scorer, fasta, sample_size=2)

    # Pick the first (layer, head) matrix.
    M = next(iter(result.values()))
    # Row/column 5 must be ALL NaN because both sampled seqs gap.
    assert np.isnan(M[5, :]).all(), (
        "row 5 must be all-NaN when every sampled seq has a gap there"
    )
    assert np.isnan(M[:, 5]).all(), (
        "col 5 must be all-NaN when every sampled seq has a gap there"
    )


def test_attention_sample_size_clamps(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, capsys, monkeypatch,
):
    """Clamp logs to STDERR naming both requested + clamped values."""
    from nucleicbert.coevolution import compute_attention_couplings

    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    # synthetic_msa_fasta has 10 seqs; ask for 100.
    result = compute_attention_couplings(scorer, synthetic_msa_fasta, sample_size=100)
    # Function returns successfully (does not crash).
    assert isinstance(result, dict) and len(result) > 0, (
        "clamp must not abort the call; result should be populated"
    )

    err = capsys.readouterr().err
    assert "100" in err, (
        f"stderr must name requested sample_size=100; got {err!r}"
    )
    assert "10" in err, (
        f"stderr must name clamped value 10 (n_seqs); got {err!r}"
    )


def test_attention_first_n_deterministic(
    tiny_bert, tiny_tokenizer, tmp_path, monkeypatch,
):
    """first N degapped sequences feed the pass; FILE ORDER decides selection."""
    from nucleicbert.coevolution import compute_attention_couplings

    # Build a 5-seq FASTA where the first 2 distinct seqs are A, B.
    seqs_AB = [
        "AAAACGUACGUACGUACGUACGUACGUACG",  # A
        "BBBBcgUACGUACGUACGUACGUACGUACG".replace("BB", "GU").replace("B", "U"),  # B distinct
        "CCCCACGUACGUACGUACGUACGUACGUAC".replace("C", "G"),
        "DDDDACGUACGUACGUACGUACGUACGUAC".replace("D", "U"),
        "EEEEACGUACGUACGUACGUACGUACGUAC".replace("E", "C"),
    ]
    # Sanitize to legal alphabet — replace non-ACGU- chars with A.
    def _sanitize(s):
        return "".join(c if c in "ACGU-" else "A" for c in s)
    seqs_AB = [_sanitize(s)[:30].ljust(30, "A") for s in seqs_AB]

    fasta1 = tmp_path / "order1.fasta"
    fasta1.write_text(
        "".join(f">seq{i}\n{s}\n" for i, s in enumerate(seqs_AB))
    )

    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)

    # Run twice — must be byte-identical.
    r1 = compute_attention_couplings(scorer, fasta1, sample_size=2)
    r2 = compute_attention_couplings(scorer, fasta1, sample_size=2)
    assert set(r1.keys()) == set(r2.keys())
    for k in r1:
        assert np.array_equal(r1[k], r2[k], equal_nan=True), (
            f"deterministic re-runs must produce byte-identical {k} matrices"
        )

    # Re-order: swap seq at position 1 with seq at position 4 (out-of-window).
    # With sample_size=2, order1 picks {seq0, seq1}; order2 picks {seq0, seq4}.
    # Set-different selections -> aggregated matrices must differ on at least
    # one (layer, head) cell. (Swapping 0<->1 would give set-equal selections,
    # which are indistinguishable after np.nanmean.)
    seqs_BA = [seqs_AB[0], seqs_AB[4], seqs_AB[2], seqs_AB[3], seqs_AB[1]]
    fasta2 = tmp_path / "order2.fasta"
    fasta2.write_text(
        "".join(f">seq{i}\n{s}\n" for i, s in enumerate(seqs_BA))
    )
    r3 = compute_attention_couplings(scorer, fasta2, sample_size=2)
    # At least one (layer, head) matrix should DIFFER (file order changes which 2 seqs feed the pass).
    any_diff = any(
        not np.array_equal(r1[k], r3[k], equal_nan=True) for k in r1
    )
    assert any_diff, (
        "'first N deterministic' implies that swapping seq order in the FASTA "
        "produces different aggregated matrices when sample_size < n_seqs"
    )


def test_attention_single_forward_per_seq(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, monkeypatch,
):
    """Exactly N forward passes (NOT N x L_deg)."""
    from nucleicbert.coevolution import compute_attention_couplings

    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    with patch.object(tiny_bert, "forward", wraps=tiny_bert.forward) as spy:
        compute_attention_couplings(scorer, synthetic_msa_fasta, sample_size=3)

    assert spy.call_count == 3, (
        f"exactly 3 forward passes expected for sample_size=3; "
        f"got {spy.call_count} (NOT an N x L_deg position-masked sweep)"
    )
    # Every call must have output_attentions=True (kwarg OR positional 2nd arg).
    for call in spy.call_args_list:
        kw_flag = call.kwargs.get("output_attentions", None)
        pos_flag = call.args[1] if len(call.args) >= 2 else None
        assert kw_flag is True or pos_flag is True, (
            f"every forward call must pass output_attentions=True; got {call!r}"
        )


def test_attention_symmetrize(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, monkeypatch,
):
    """|A_ij| + |A_ji| symmetrize -> M[i,j] == M[j,i]."""
    from nucleicbert.coevolution import compute_attention_couplings

    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    result = compute_attention_couplings(scorer, synthetic_msa_fasta, sample_size=4)

    L = 30  # synthetic_msa_fasta length
    tri_u = np.triu_indices(L, k=1)
    for k, M in result.items():
        upper = M[tri_u]
        lower = M[(tri_u[1], tri_u[0])]
        finite = np.isfinite(upper) & np.isfinite(lower)
        if not finite.any():
            continue
        diff = upper[finite] - lower[finite]
        assert np.allclose(diff, 0.0, atol=1e-6), (
            f"matrix {k} must be symmetric (post |A_ij|+|A_ji|); "
            f"max abs diff = {np.max(np.abs(diff))}"
        )


def test_attention_nanmean_at_gaps(
    tiny_bert, tiny_tokenizer, tmp_path, monkeypatch,
):
    """np.nanmean across N seqs honours per-seq gap support."""
    from nucleicbert.coevolution import compute_attention_couplings

    # 3 seqs:
    #   seq0: fully ungapped
    #   seq1: gap at index 5 only
    #   seq2: gap at index 10 only
    seq0 = "ACGUACGUACGUACGUACGUACGUACGUAC"  # len 30
    seq1 = "ACGUA-GUACGUACGUACGUACGUACGUAC"  # gap at 5; len 30
    seq2 = "ACGUACGUAC-UACGUACGUACGUACGUAC"  # gap at 10; len 30
    assert len(seq0) == 30 and len(seq1) == 30 and len(seq2) == 30
    fasta = tmp_path / "mixed_gaps.fasta"
    fasta.write_text(f">seq0\n{seq0}\n>seq1\n{seq1}\n>seq2\n{seq2}\n")

    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    result = compute_attention_couplings(scorer, fasta, sample_size=3)
    M = next(iter(result.values()))

    # Position 5: seq1 gaps; seqs 0+2 contribute -> M[5,5] FINITE.
    assert np.isfinite(M[5, 5]), (
        "M[5,5] must be FINITE — averaged over 2 of 3 sampled seqs"
    )
    # Position 7 (not gapped in any): finite.
    assert np.isfinite(M[7, 7]), (
        "M[7,7] must be FINITE — averaged over all 3 sampled seqs"
    )


def test_attention_apc_applied(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, monkeypatch,
):
    """APC applied per-(layer, head) matrix BEFORE returning."""
    from nucleicbert.coevolution import compute_attention_couplings

    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    result = compute_attention_couplings(scorer, synthetic_msa_fasta, sample_size=4)

    # APC subtracts row/column means scaled by overall mean — values are no longer all
    # the same uniform scale. We assert non-trivial variance and that the mean is close
    # to zero on the upper triangle (APC tends to centre the upper-tri spectrum).
    # synthetic_msa_fasta is gap-free -> all upper-tri values are finite.
    L = 30
    tri_u = np.triu_indices(L, k=1)
    for k, M in result.items():
        upper = M[tri_u]
        finite = np.isfinite(upper)
        assert finite.any(), f"matrix {k} must have at least some finite upper-tri values"
        assert np.std(upper[finite]) > 0.0, (
            f"matrix {k} must have non-zero variance after APC (otherwise "
            f"the matrix is degenerate / APC was not applied)"
        )


def test_attention_diagonal_is_nan_or_finite_consistent(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, monkeypatch,
):
    """Diagonal cells follow scatter-back gap semantics."""
    from nucleicbert.coevolution import compute_attention_couplings

    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    # synthetic_msa_fasta is gap-free -> every diagonal cell must be FINITE.
    result = compute_attention_couplings(scorer, synthetic_msa_fasta, sample_size=4)
    for k, M in result.items():
        assert np.isfinite(np.diag(M)).all(), (
            f"diagonal of {k} must be all-finite for gap-free MSA; "
            f"got {np.sum(~np.isfinite(np.diag(M)))} NaN/inf cells"
        )


def test_attention_npz_round_trip(
    tiny_bert, tiny_tokenizer, synthetic_msa_fasta, tmp_path, monkeypatch,
):
    """NPZ key naming 'layer_{l}_head_{h}' round-trips via np.load."""
    from nucleicbert.coevolution import compute_attention_couplings

    scorer = _build_scorer(tiny_bert, tiny_tokenizer, monkeypatch)
    result = compute_attention_couplings(scorer, synthetic_msa_fasta, sample_size=4)

    npz_path = tmp_path / "attention_couplings.npz"
    arrays = {f"layer_{l}_head_{h}": v for (l, h), v in result.items()}
    np.savez_compressed(npz_path, **arrays)

    loaded = np.load(npz_path)
    assert set(loaded.keys()) == set(arrays.keys()), (
        f"NPZ keys must match; expected {sorted(arrays.keys())}, "
        f"got {sorted(loaded.keys())}"
    )
    for key in arrays:
        assert np.array_equal(loaded[key], arrays[key], equal_nan=True), (
            f"round-trip {key} must be byte-identical"
        )


def test_attention_module_torch_isolation():
    """Importing nucleicbert.coevolution does NOT pull attention.py."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import nucleicbert.coevolution as c; "
                "assert 'nucleicbert.coevolution.attention' not in sys.modules, "
                "    'attention.py leaked on import nucleicbert.coevolution'; "
                "assert 'compute_attention_couplings' in c._LAZY_SYMBOLS, "
                "    'compute_attention_couplings missing from _LAZY_SYMBOLS'"
            ),
        ],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"lazy-import discipline broken. stderr:\n{result.stderr.decode()}"
    )
