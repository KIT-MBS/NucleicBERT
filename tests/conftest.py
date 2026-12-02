"""Shared pytest fixtures for the NucleicBERT pairwise-dependency-analysis test suite.

All fixtures are session-scoped — built once per pytest run, shared across all
test functions. BERT instantiation is deterministic, so there is no isolation risk.
"""
# Matplotlib Agg backend must be set BEFORE any pyplot import in the process.
# Agg is non-interactive and works
# on headless machines; fig.savefig() still writes PNGs correctly.
import matplotlib  # noqa: E402
matplotlib.use("Agg")

import random
from pathlib import Path

import pytest
import torch
from transformers import PreTrainedTokenizerFast

from nucleicbert.models.bert import BERT

# Anchor the tokenizer path to the repo root (= parent of tests/).
# Using __file__ makes this independent of CWD at invocation time.
_TOKENIZER_PATH = (
    Path(__file__).parent.parent / "nucleicbert" / "tokenizers" / "noncoding_seqs.json"
)


@pytest.fixture(scope="session")
def tiny_bert() -> BERT:
    """A minimal BERT model for fast fixture smoke tests.

    Parameters:
      hidden=32, num_heads=2, num_layers=2, max_length=64, vocab_size=25.
    A forward pass on a batch of 2 sequences of length 10 returns logits
    of shape [2, 10, 25].
    """
    return BERT(
        vocab_size=25,
        hidden_size=32,
        num_attention_heads=2,
        num_hidden_layers=2,
        max_length=64,
        position_embedding="learned",
    )


@pytest.fixture(scope="session")
def tiny_tokenizer() -> PreTrainedTokenizerFast:
    """The project's HuggingFace BPE tokenizer (nucleicbert/tokenizers/noncoding_seqs.json).

    Vocab size 25; A/C/G/U map (after lowercase normalization) to token IDs 6/8/11/20.
    """
    return PreTrainedTokenizerFast(tokenizer_file=str(_TOKENIZER_PATH))


@pytest.fixture(scope="session")
def synthetic_sequence() -> str:
    """A deterministic RNA string of length 20 over the {A, C, G, U} alphabet."""
    rng = random.Random(42)  # fixed seed → deterministic across runs
    return "".join(rng.choices("ACGU", k=20))


@pytest.fixture(scope="session")
def synthetic_msa_fasta(tmp_path_factory) -> Path:
    """A valid FASTA file containing 10 aligned RNA sequences of equal length.

    Uses tmp_path_factory (session-scoped) so the file is created once per
    pytest run and cleaned up automatically. Requesting the
    function-scoped `tmp_path` here would raise ScopeMismatch.
    """
    tmp = tmp_path_factory.mktemp("msa")
    fasta_path = tmp / "synthetic_msa.fasta"
    rng = random.Random(0)
    seq_len = 30
    with fasta_path.open("w") as f:
        for i in range(10):
            seq = "".join(rng.choices("ACGU", k=seq_len))
            f.write(f">seq{i}\n{seq}\n")
    return fasta_path


@pytest.fixture(scope="session")
def gapped_msa_fasta(tmp_path_factory) -> Path:
    """A FASTA file with 3 aligned sequences of equal length 10, containing gap characters.

    Sequences (all length 10 — _parse_fasta accepts this):
      seq0: ACGUACGUAC  (no gaps)
      seq1: ACG--CGUAC  (gaps at aligned positions 3, 4)
      seq2: -CGUACGU--  (gaps at aligned positions 0, 8, 9)

    Session-scoped via tmp_path_factory (function-scoped tmp_path
    cannot be requested from a session-scoped fixture).
    """
    tmp = tmp_path_factory.mktemp("gapped")
    fasta_path = tmp / "gapped_msa.fasta"
    with fasta_path.open("w") as f:
        f.write(">seq0\nACGUACGUAC\n")
        f.write(">seq1\nACG--CGUAC\n")
        f.write(">seq2\n-CGUACGU--\n")
    return fasta_path


@pytest.fixture(scope="session")
def averaged_matrices() -> dict:
    """Deterministic averaged coupling matrices for 3 methods (heatmap input).

    Shape: dict[str, np.ndarray] — 3 keys (mi, dca, jsd) mapping to symmetric
    [10, 10] float32 matrices built from a seeded RNG. Diagonal is zero.
    """
    import numpy as np
    rng = np.random.default_rng(42)
    out: dict = {}
    for method in ("mi", "dca", "jsd"):
        m = rng.standard_normal((10, 10)).astype(np.float32)
        m = (m + m.T) / 2.0            # symmetrize
        np.fill_diagonal(m, 0.0)
        out[method] = m                # [10, 10]
    return out


@pytest.fixture(scope="session")
def per_seq_metrics() -> dict:
    """Deterministic per-sequence metric collections (distribution-plot input).

    Shape: dict[metric][method][baseline] = list[float] of length N=8.
    2 metrics (spearman_r, topk_overlap) x 4 methods (logprob, mutation, jsd,
    ensemble) x 2 baselines (mi, dca) x N=8 per-sequence values.
    """
    import numpy as np
    rng = np.random.default_rng(123)
    out: dict = {}
    for metric in ("spearman_r", "topk_overlap"):
        out[metric] = {}
        for method in ("logprob", "mutation", "jsd", "ensemble"):
            out[metric][method] = {}
            for baseline in ("mi", "dca"):
                out[metric][method][baseline] = rng.uniform(0.0, 1.0, size=8).astype(float).tolist()
    return out


@pytest.fixture(scope="session")
def summary_stats(per_seq_metrics) -> dict:
    """Deterministic summary statistics (summary-plot input).

    Shape: dict[method][baseline][metric] = {"mean": float, "std": float}.
    Computed from per_seq_metrics so the two fixtures agree numerically.
    Includes the ensemble method alongside logprob/mutation/jsd.
    """
    import numpy as np
    out: dict = {}
    for method in ("logprob", "mutation", "jsd", "ensemble"):
        out[method] = {}
        for baseline in ("mi", "dca"):
            out[method][baseline] = {}
            for metric in ("spearman_r", "topk_overlap"):
                values = per_seq_metrics[metric][method][baseline]
                out[method][baseline][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                }
    return out


@pytest.fixture(scope="session")
def contacts_array():
    """Deterministic known-contacts array (contact-overlay input).

    Shape: np.ndarray [4, 2] int. All (i, j) pairs satisfy 0 <= i < j < 10
    so they fit inside the 10x10 averaged_matrices fixture.
    """
    import numpy as np
    return np.array([[0, 5], [1, 7], [2, 8], [3, 9]], dtype=np.int64)
