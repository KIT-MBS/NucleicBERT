"""tests/coevolution/test_multi_gpu.py — real-GPU determinism.

Entire module is skipped on dev machines with
<2 CUDA devices (torch.cuda.device_count() read at import-time — this is
safe: device_count() does NOT initialize the CUDA context).

score_msa_multi_gpu runs with TF32 disabled here. On A100/H100 hardware this test MUST produce
np.array_equal matches across ranks; np.allclose passing while
np.array_equal fails is the canonical TF32-leaked-through failure.

Uses EXPLICIT config_dict + tokenizer_path (worker signature is
spawn-safe, no NB_CONFIG monkeypatch).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch


_GPU_COUNT = torch.cuda.device_count()
pytestmark = pytest.mark.skipif(
    _GPU_COUNT < 2,
    reason=f"requires 2+ CUDA devices (found {_GPU_COUNT})",
)


_TINY_CONFIG = {
    "vocab_size": 25, "hidden_size": 32, "num_attention_heads": 2,
    "num_hidden_layers": 2, "dropout": 0.1, "max_length": 128,
    "position_embedding": "learned",
}


def _write_tiny_ckpt(tmp_path):
    from nucleicbert.models.bert import BERT
    bert = BERT(**_TINY_CONFIG).eval()
    ckpt = tmp_path / "tiny_gpu.ckpt"
    torch.save({"state_dict": {f"model.{k}": v for k, v in bert.state_dict().items()}}, ckpt)
    return ckpt


def _repo_tokenizer_path():
    return str(
        Path(__file__).resolve().parent.parent.parent
        / "nucleicbert" / "tokenizers" / "noncoding_seqs.json"
    )


def test_gpu_determinism(synthetic_msa_fasta, tmp_path, tiny_tokenizer):
    """multi-GPU output is bit-identical to single-GPU (cuda:0) output.

    TF32 is default on A100+; worker MUST disable it
    (torch.backends.cuda.matmul.allow_tf32 = False + set_float32_matmul_precision("highest")).
    Failure signature: np.allclose passes, np.array_equal fails.
    """
    ckpt = _write_tiny_ckpt(tmp_path)

    from nucleicbert.models.bert import BERT
    from nucleicbert.coevolution import CouplingScorer
    from nucleicbert.coevolution.msa_scoring import score_msa, score_msa_multi_gpu

    # Single-device reference: cuda:0 with TF32 disabled (must match worker settings).
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False

    bert = BERT(**_TINY_CONFIG)
    sd = torch.load(ckpt, weights_only=False, map_location="cuda:0")["state_dict"]
    bert.load_state_dict({k.removeprefix("model."): v for k, v in sd.items()})
    bert.to("cuda:0").eval()
    scorer = CouplingScorer(bert, tiny_tokenizer, device="cuda:0", batch_size=8)
    single = score_msa(synthetic_msa_fasta, scorer, include_epistasis=False)

    # Multi-device: 2 workers on cuda:0 + cuda:1. EXPLICIT config_dict + tokenizer_path.
    # tf32=False keeps the bit-identical contract this test exists to protect;
    # production callers default tf32=True for Ampere speedup.
    multi = score_msa_multi_gpu(
        synthetic_msa_fasta, ckpt, devices=["cuda:0", "cuda:1"],
        batch_size=8, include_epistasis=False,
        config_dict=_TINY_CONFIG,
        tokenizer_path=_repo_tokenizer_path(),
        tf32=False,
    )

    assert set(single.keys()) == set(multi.keys())
    for method in single.keys():
        for i, (s, m) in enumerate(zip(single[method], multi[method])):
            assert np.array_equal(s, m, equal_nan=True), (
                f"GPU drift: method={method} idx={i}. "
                f"np.allclose={np.allclose(s, m, equal_nan=True)}; "
                "if allclose passes but array_equal fails, worker likely left TF32 enabled."
            )
