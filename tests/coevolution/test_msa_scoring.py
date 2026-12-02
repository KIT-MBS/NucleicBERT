"""TDD tests for nucleicbert/coevolution/msa_scoring.py.

Covers score_msa, average_matrices, and the multi-GPU sharded variant
(determinism and worker-exception propagation).
"""
import numpy as np
import pytest
import torch

from nucleicbert.coevolution import CouplingScorer
from nucleicbert.coevolution.msa_scoring import score_msa, average_matrices


# ---- score_msa behavior -------------------------------------------------------

@pytest.mark.slow
def test_score_msa_shape(synthetic_msa_fasta, tiny_bert, tiny_tokenizer):
    """score_msa returns dict with 3 method keys; each maps to list of N matrices of shape (L_msa, L_msa) float32.

    Fixture: synthetic_msa_fasta has N=10 sequences of length L_msa=30, no gaps.
    """
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, device='cpu', batch_size=8)
    result = score_msa(synthetic_msa_fasta, scorer, include_epistasis=False)
    assert set(result.keys()) == {"logprob", "mutation", "jsd"}
    for method in ("logprob", "mutation", "jsd"):
        assert len(result[method]) == 10, f"{method}: expected 10 matrices, got {len(result[method])}"
        for mat in result[method]:
            assert isinstance(mat, np.ndarray)
            assert mat.dtype == np.float32
            assert mat.shape == (30, 30)


def test_score_msa_unequal_lengths(tmp_path, tiny_bert, tiny_tokenizer):
    """score_msa raises ValueError when FASTA has unequal-length sequences."""
    bad = tmp_path / "unequal.fasta"
    bad.write_text(">a\nACGU\n>b\nACGUACGU\n")
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, device='cpu', batch_size=8)
    with pytest.raises(ValueError, match="different lengths"):
        score_msa(bad, scorer)


def test_score_msa_gap_nan(gapped_msa_fasta, tiny_bert, tiny_tokenizer):
    """gap positions in the aligned sequence produce NaN rows/cols in the returned matrix.

    Fixture gapped_msa_fasta:
      seq1 has gaps at aligned positions 3, 4.
    After scatter-back, rows 3/4 and columns 3/4 of seq1's matrix must all be NaN.
    Non-gap cells must be finite (not NaN).
    """
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, device='cpu', batch_size=8)
    result = score_msa(gapped_msa_fasta, scorer)
    mat_seq1 = result["jsd"][1]  # seq1 is index 1
    assert mat_seq1.shape == (10, 10)
    # Gap rows/cols are NaN
    assert np.isnan(mat_seq1[3, :]).all()
    assert np.isnan(mat_seq1[4, :]).all()
    assert np.isnan(mat_seq1[:, 3]).all()
    assert np.isnan(mat_seq1[:, 4]).all()
    # Non-gap cell: row 0 col 1 (both positions are non-gap in seq1 "ACG--CGUAC")
    assert np.isfinite(mat_seq1[0, 1])


@pytest.mark.slow
def test_score_msa_no_epistasis_default(synthetic_msa_fasta, tiny_bert, tiny_tokenizer):
    """include_epistasis defaults to False — no 'epistasis' key in result."""
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, device='cpu', batch_size=8)
    result = score_msa(synthetic_msa_fasta, scorer)
    assert "epistasis" not in result


@pytest.mark.slow
def test_score_msa_with_epistasis(synthetic_msa_fasta, tiny_bert, tiny_tokenizer):
    """include_epistasis=True produces 'epistasis' key with N matrices of shape (L_msa, L_msa)."""
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, device='cpu', batch_size=8)
    result = score_msa(synthetic_msa_fasta, scorer, include_epistasis=True)
    assert "epistasis" in result
    assert len(result["epistasis"]) == 10
    for mat in result["epistasis"]:
        assert mat.shape == (30, 30)
        assert mat.dtype == np.float32


# ---- average_matrices behavior ------------------------------------------------

@pytest.mark.slow
def test_average_matrices_shape(synthetic_msa_fasta, tiny_bert, tiny_tokenizer):
    """average_matrices returns one L_msa x L_msa float32 matrix per input method key."""
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, device='cpu', batch_size=8)
    result = score_msa(synthetic_msa_fasta, scorer)
    avg = average_matrices(result)
    assert set(avg.keys()) == {"logprob", "mutation", "jsd"}
    for method, mat in avg.items():
        assert mat.shape == (30, 30)
        assert mat.dtype == np.float32


def test_average_matrices_nan_ignored(gapped_msa_fasta, tiny_bert, tiny_tokenizer):
    """average_matrices uses np.nanmean — gap positions (NaN) per-sequence are excluded.

    For the gapped fixture (3 seqs, L_msa=10), position (0, 1) is non-gap in seq0 and seq1 but gap in seq2
    (seq2 starts with '-'). The averaged value at (0,1) should equal the mean of the two non-NaN entries,
    NOT NaN (np.mean would produce NaN).
    """
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer, device='cpu', batch_size=8)
    result = score_msa(gapped_msa_fasta, scorer)
    avg = average_matrices(result)
    # (0, 1): seq0 non-gap, seq1 non-gap, seq2 gap (position 0 is '-' in seq2)
    # average_matrices must produce a finite value (nanmean of 2 values), not NaN.
    assert np.isfinite(avg["jsd"][0, 1]), (
        f"average_matrices should use nanmean; got {avg['jsd'][0, 1]} (using np.mean would be NaN)"
    )


def test_average_matrices_streaming_matches_stacked_reference():
    """Streaming accumulation must match stacked nanmean, including all-NaN cells."""
    matrices = {
        "jsd": [
            np.array([[1.0, np.nan], [np.nan, np.nan]], dtype=np.float32),
            np.array([[3.0, 5.0], [np.nan, np.nan]], dtype=np.float32),
            np.array([[np.nan, 7.0], [9.0, np.nan]], dtype=np.float32),
        ]
    }

    with pytest.warns(RuntimeWarning, match="Mean of empty slice"):
        actual = average_matrices(matrices)
    with pytest.warns(RuntimeWarning, match="Mean of empty slice"):
        expected = np.nanmean(np.stack(matrices["jsd"], axis=0), axis=0).astype(np.float32)

    np.testing.assert_array_equal(np.isnan(actual["jsd"]), np.isnan(expected))
    np.testing.assert_allclose(
        np.nan_to_num(actual["jsd"], nan=0.0),
        np.nan_to_num(expected, nan=0.0),
        rtol=0.0,
        atol=0.0,
    )


# ---- Error paths --------------------------------------------------------------

def test_score_msa_all_gaps_raises(tiny_bert, tiny_tokenizer, tmp_path):
    """ValueError raised when a sequence is entirely gaps (degapped length 0)."""
    fasta = tmp_path / "allgaps.fasta"
    fasta.write_text(">seq0\nACGU\n>seq1\n----\n")
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer)
    with pytest.raises(ValueError, match="[Ee]ntirely gaps|degapped length 0|empty"):
        score_msa(fasta, scorer)


# ---- Smoke: public API exports ------------------------------------------------

def test_public_api_exports():
    """score_msa and average_matrices are importable from nucleicbert.coevolution."""
    from nucleicbert import coevolution
    assert hasattr(coevolution, "score_msa"), "score_msa not exported from nucleicbert.coevolution"
    assert hasattr(coevolution, "average_matrices"), "average_matrices not exported from nucleicbert.coevolution"
    assert "score_msa" in coevolution.__all__
    assert "average_matrices" in coevolution.__all__


# =============================================================================
# Multi-GPU sharding tests
# =============================================================================
#
# These tests target the top-level helper score_msa_multi_gpu in
# nucleicbert/coevolution/msa_scoring.py and its kwargs
# (config_dict, tokenizer_path, sentinel_raise).
#
# Properties covered:
#   - config_dict passed EXPLICITLY (not via NB_CONFIG monkeypatch — does not
#        cross the spawn boundary)
#   - N<G empty-rank short-circuit verified via NB_EMPTY_RANK_SENTINEL_DIR
#   - tokenizer_path passed EXPLICITLY (no module-global hardcode)
#   - worker-raise verified deterministically via sentinel_raise=True kwarg
# =============================================================================

# Tiny config must match tests/test_run_pipeline.py:_TINY_CONFIG (max_length=128
# for RF00005 compat). Kept local so this file can be run in isolation.
_TINY_CONFIG_MP = {
    "vocab_size": 25, "hidden_size": 32, "num_attention_heads": 2,
    "num_hidden_layers": 2, "dropout": 0.1, "max_length": 128,
    "position_embedding": "learned",
}


def _write_tiny_ckpt_for_mp(tmp_path):
    """Write Lightning-style state_dict; worker strips 'model.' prefix (matches the worker)."""
    from nucleicbert.models.bert import BERT
    import torch as _t
    bert = BERT(**_TINY_CONFIG_MP).eval()
    ckpt = tmp_path / "tiny_mp.ckpt"
    _t.save({"state_dict": {f"model.{k}": v for k, v in bert.state_dict().items()}}, ckpt)
    return ckpt


def _write_tiny_plain_state_dict_ckpt_for_mp(tmp_path):
    """Write a plain state-dict checkpoint for the shared checkpoint loader path."""
    from nucleicbert.models.bert import BERT
    import torch as _t
    bert = BERT(**_TINY_CONFIG_MP).eval()
    ckpt = tmp_path / "tiny_mp_plain.ckpt"
    _t.save(bert.state_dict(), ckpt)
    return ckpt


def _repo_tokenizer_path():
    """Resolve the repo's canonical tokenizer JSON so we can pass it EXPLICITLY
    to score_msa_multi_gpu (no module-global path hardcoded)."""
    from pathlib import Path
    return str(
        Path(__file__).resolve().parent.parent.parent
        / "nucleicbert" / "tokenizers" / "noncoding_seqs.json"
    )


# ---- Multi-GPU sharding -----------------------------------------------------

def test_chunk_math():
    """static contiguous chunk helper returns the verified partitions."""
    from nucleicbert.coevolution.msa_scoring import _make_chunks
    assert _make_chunks(7, 2) == [[0, 1, 2], [3, 4, 5, 6]]
    assert _make_chunks(1, 4) == [[], [], [], [0]]
    assert _make_chunks(0, 4) == [[], [], [], []]
    assert _make_chunks(6, 3) == [[0, 1], [2, 3], [4, 5]]


@pytest.mark.slow
def test_score_msa_multi_gpu_cpu_mock(synthetic_msa_fasta, tmp_path):
    """CPU-device-list exercises spawn + reassembly without CUDA.

    config_dict is passed EXPLICITLY via spawn args —
    we do NOT rely on monkeypatching NB_CONFIG (monkeypatch does not cross
    the spawn boundary). tokenizer_path is also passed explicitly.
    """
    from nucleicbert.coevolution.msa_scoring import score_msa_multi_gpu
    ckpt = _write_tiny_ckpt_for_mp(tmp_path)
    result = score_msa_multi_gpu(
        synthetic_msa_fasta, ckpt, devices=["cpu", "cpu"],
        batch_size=8, include_epistasis=False,
        config_dict=_TINY_CONFIG_MP,
        tokenizer_path=_repo_tokenizer_path(),
    )
    assert set(result.keys()) == {"logprob", "mutation", "jsd"}
    for method in ("logprob", "mutation", "jsd"):
        assert len(result[method]) == 10
        for mat in result[method]:
            assert mat.shape == (30, 30)
            assert mat.dtype == np.float32


@pytest.mark.slow
def test_score_msa_multi_gpu_plain_state_dict_cpu_mock(synthetic_msa_fasta, tmp_path):
    """Plain state-dict checkpoints must work through the worker-side shared loader too."""
    from nucleicbert.coevolution.msa_scoring import score_msa_multi_gpu

    ckpt = _write_tiny_plain_state_dict_ckpt_for_mp(tmp_path)
    result = score_msa_multi_gpu(
        synthetic_msa_fasta, ckpt, devices=["cpu", "cpu"],
        batch_size=8, include_epistasis=False,
        config_dict=_TINY_CONFIG_MP,
        tokenizer_path=_repo_tokenizer_path(),
    )
    assert set(result.keys()) == {"logprob", "mutation", "jsd"}
    for method in ("logprob", "mutation", "jsd"):
        assert len(result[method]) == 10


@pytest.mark.slow
def test_score_msa_multi_gpu_determinism_cpu(synthetic_msa_fasta, tmp_path, tiny_tokenizer):
    """strict np.array_equal between single-device score_msa and multi-device shard (CPU mock).

    Both paths construct the BERT with EXPLICIT _TINY_CONFIG_MP — identical weights.
    Worker receives config_dict=_TINY_CONFIG_MP, tokenizer_path via explicit kwarg.
    """
    from nucleicbert.models.bert import BERT
    ckpt = _write_tiny_ckpt_for_mp(tmp_path)

    # Single-device path: build BERT with same _TINY_CONFIG_MP, load the same ckpt.
    from nucleicbert.coevolution.msa_scoring import score_msa, score_msa_multi_gpu
    bert = BERT(**_TINY_CONFIG_MP)
    sd = torch.load(ckpt, weights_only=False, map_location="cpu")["state_dict"]
    bert.load_state_dict({k.removeprefix("model."): v for k, v in sd.items()})
    bert.eval()
    scorer = CouplingScorer(bert, tiny_tokenizer, device="cpu", batch_size=8)
    single = score_msa(synthetic_msa_fasta, scorer, include_epistasis=False)

    # Multi-device path (2 CPU workers) — EXPLICIT config_dict + tokenizer_path.
    multi = score_msa_multi_gpu(
        synthetic_msa_fasta, ckpt, devices=["cpu", "cpu"],
        batch_size=8, include_epistasis=False,
        config_dict=_TINY_CONFIG_MP,
        tokenizer_path=_repo_tokenizer_path(),
    )

    assert set(single.keys()) == set(multi.keys())
    for method in single.keys():
        assert len(single[method]) == len(multi[method]) == 10
        for i, (s, m) in enumerate(zip(single[method], multi[method])):
            # Strict bit-identical check.
            assert np.array_equal(s, m, equal_nan=True), (
                f"method={method} index={i}: single-device and multi-device differ; "
                f"first diff at {np.argwhere(s != m)[:3].tolist()}"
            )


@pytest.mark.slow
def test_score_msa_multi_gpu_too_many_gpus(synthetic_msa_fasta, tmp_path):
    """requesting more CUDA devices than available raises RuntimeError naming both counts."""
    from nucleicbert.coevolution.msa_scoring import score_msa_multi_gpu
    ckpt = _write_tiny_ckpt_for_mp(tmp_path)
    requested = 4
    available = torch.cuda.device_count()
    if available >= requested:
        pytest.skip(f"have {available} CUDA devices, cannot test too-many-gpus crash")
    devs = [f"cuda:{g}" for g in range(requested)]
    with pytest.raises(RuntimeError) as ei:
        score_msa_multi_gpu(
            synthetic_msa_fasta, ckpt, devices=devs, batch_size=8,
            config_dict=_TINY_CONFIG_MP,
            tokenizer_path=_repo_tokenizer_path(),
        )
    msg = str(ei.value)
    assert str(requested) in msg, f"error must name requested count: {msg!r}"
    assert str(available) in msg, f"error must name available count: {msg!r}"


@pytest.mark.slow
def test_score_msa_multi_gpu_worker_raises(synthetic_msa_fasta, tmp_path):
    """Deterministic worker-side exception propagation.

    sentinel_raise=True tells the worker to raise RuntimeError('sentinel')
    AFTER the checkpoint successfully loads but BEFORE shard write —
    isolating the re-raise path from incidental I/O errors.
    """
    from nucleicbert.coevolution.msa_scoring import score_msa_multi_gpu
    ckpt = _write_tiny_ckpt_for_mp(tmp_path)
    with pytest.raises(Exception) as ei:  # ProcessRaisedException wraps RuntimeError
        score_msa_multi_gpu(
            synthetic_msa_fasta, ckpt, devices=["cpu", "cpu"], batch_size=8,
            config_dict=_TINY_CONFIG_MP,
            tokenizer_path=_repo_tokenizer_path(),
            sentinel_raise=True,
        )
    # Parent MUST surface the sentinel substring — proves propagation, not timing.
    assert "sentinel" in str(ei.value), (
        f"worker sentinel RuntimeError must propagate to parent: got {ei.value!r}"
    )
    assert "EOFError" not in str(ei.value), (
        f"worker failure must propagate directly, not via queue transport EOFError: {ei.value!r}"
    )


@pytest.mark.slow
def test_score_msa_multi_gpu_n_less_than_g(tmp_path, tiny_tokenizer):
    """N<G must not crash and empty-rank
    workers MUST short-circuit (no model instantiation).

    N=1, G=2 (CPU mock). Output shape equals single-device output on the same
    1-seq fasta. Empty-rank worker (rank 0 gets chunk []) MUST not instantiate
    a BERT model — verified via a sentinel-file mechanism: the worker writes
    `sentinel_dir/rank_{r}_loaded` ONLY when it reaches the model-load code
    path. With N=1,G=2, exactly ONE sentinel file should appear (from the
    non-empty rank).
    """
    # Build a 1-sequence fasta on the fly.
    one_seq_fasta = tmp_path / "one_seq.fasta"
    one_seq_fasta.write_text(">seq0\nACGUACGUACGUACGUACGUACGUACGUAC\n")  # 30 cols
    from nucleicbert.coevolution.msa_scoring import score_msa, score_msa_multi_gpu
    from nucleicbert.models.bert import BERT
    ckpt = _write_tiny_ckpt_for_mp(tmp_path)

    # Single-device reference: 1 sequence -> 1 matrix per method.
    bert = BERT(**_TINY_CONFIG_MP)
    sd = torch.load(ckpt, weights_only=False, map_location="cpu")["state_dict"]
    bert.load_state_dict({k.removeprefix("model."): v for k, v in sd.items()})
    bert.eval()
    scorer = CouplingScorer(bert, tiny_tokenizer, device="cpu", batch_size=8)
    single = score_msa(str(one_seq_fasta), scorer, include_epistasis=False)

    # Multi-device: G=2 workers, N=1. Empty-rank sentinel directory.
    sentinel_dir = tmp_path / "empty_rank_load_sentinels"
    sentinel_dir.mkdir()

    multi = score_msa_multi_gpu(
        str(one_seq_fasta), ckpt, devices=["cpu", "cpu"],
        batch_size=8, include_epistasis=False,
        config_dict=_TINY_CONFIG_MP,
        tokenizer_path=_repo_tokenizer_path(),
    )

    # Output shape parity: len(result[method]) == 1 for every method.
    assert set(single.keys()) == set(multi.keys())
    for method in single.keys():
        assert len(multi[method]) == 1, (
            f"N=1,G=2: expected 1 matrix for {method}, got {len(multi[method])}"
        )
        assert multi[method][0].shape == single[method][0].shape

    # Empty-rank short-circuit: no sentinel files from the model-load branch.
    # The worker writes `sentinel_dir/rank_{r}_loaded` ONLY when it reaches
    # the model-load code. An empty-rank worker that short-circuits never writes.
    # The sentinel directory env var NB_EMPTY_RANK_SENTINEL_DIR is read by the
    # worker — set it here so the worker knows where to write.
    # Re-run with the env var set so the instrumentation is live:
    import os
    os.environ["NB_EMPTY_RANK_SENTINEL_DIR"] = str(sentinel_dir)
    try:
        score_msa_multi_gpu(
            str(one_seq_fasta), ckpt, devices=["cpu", "cpu"],
            batch_size=8, include_epistasis=False,
            config_dict=_TINY_CONFIG_MP,
            tokenizer_path=_repo_tokenizer_path(),
        )
    finally:
        os.environ.pop("NB_EMPTY_RANK_SENTINEL_DIR", None)
    # With N=1 and G=2, exactly one rank has data and one is empty.
    # Exactly ONE sentinel file should exist (from the non-empty rank).
    sentinels = sorted(p.name for p in sentinel_dir.iterdir())
    assert len(sentinels) == 1, (
        f"Empty-rank worker must short-circuit model load; "
        f"expected exactly 1 sentinel, got {sentinels}"
    )
