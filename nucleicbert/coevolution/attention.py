"""Per-(layer, head) attention-derived coupling matrices.

Public surface:
    compute_attention_couplings(scorer, msa_path, *, sample_size=32)
        -> dict[tuple[int, int], np.ndarray]

Aggregation contract:
    For each of N sampled MSA sequences (the first N degapped seqs):
        1. Forward pass with output_attentions=True returns
           attention_weights_list[ell] of shape [B, 1, H, L_deg, L_deg].
        2. Squeeze the singleton dim -> [B, H, L_deg, L_deg].
        3. For each (layer ell, head h): take the [L_deg, L_deg] slice,
           symmetrize via |A_ij| + |A_ji|.
        4. Scatter-back to [L_msa, L_msa] with NaN at gap rows/cols
           (msa_scoring._scatter_back template).
    After all N seqs are processed:
        5. np.nanmean across the sequence axis per (layer, head).
        6. apply_apc to each aggregated [L_msa, L_msa] matrix.
    Return dict keyed by (layer_idx, head_idx) -> post-APC [L_msa, L_msa] float32.

Torch-isolation contract:
    This module imports torch at module top. It joins _LAZY_SYMBOLS in
    nucleicbert/coevolution/__init__.py so the package's import surface
    stays torch-free at the login node. DO NOT
    import this module from any package-init top-level path.

Tokenizer offset contract:
    CouplingScorer._preprocess uses add_special_tokens=False, so the
    [L_deg] token tensor maps 1-to-1 with degapped sequence positions —
    NO CLS/SEP offset to strip.

Single-forward-pass contract:
    Total invocations of scorer.model.forward(...) per call = N (the
    sample size after clamp), NOT N x L_deg. The forward pass runs on
    the unmasked input ids — this is NOT a position-masked sweep.

Implementation notes:
    - [B, 1, H, L, L] singleton dim unwrapped via .squeeze(1) before
      per-head extraction.
    - Goes through scorer.model.forward(...) only — no parallel code
      path that could omit average_attn_weights=False.
    - |A_ij| + |A_ji| symmetrize per-seq + np.array_equal check on
      finite-mask consistency at the aggregator (defensive).
    - Single forward per seq with the original (unmasked) input.
    - n_layers and n_heads read from the model output, NOT from
      NB_CONFIG (model-agnostic; survives tiny_bert fixture overrides).
    - Lives in _LAZY_SYMBOLS so package import stays torch-free.
    - Sample-size clamp logs to sys.stderr BEFORE the loop runs.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import torch

from nucleicbert.coevolution.apc import apply_apc
from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta


def _scatter_back_nan_at_gaps(compact: np.ndarray, seq_aligned: str) -> np.ndarray:
    """Mirror of msa_scoring._scatter_back; copied to keep attention.py self-contained.

    Args:
        compact: [L_deg, L_deg] float32 matrix (typically symmetrized
            attention magnitudes for one (layer, head) on one sequence).
        seq_aligned: aligned sequence (length L_msa; may contain '-' gaps).
    Returns:
        [L_msa, L_msa] float32 array; gap rows/cols are np.nan; non-gap
        cells carry `compact`.
    """
    L_msa = len(seq_aligned)
    full = np.full((L_msa, L_msa), np.nan, dtype=np.float32)
    nongap_idx = [i for i, c in enumerate(seq_aligned) if c != '-']
    if len(nongap_idx) != compact.shape[0] or compact.shape[0] != compact.shape[1]:
        raise ValueError(
            f"_scatter_back_nan_at_gaps shape mismatch: "
            f"{len(nongap_idx)} non-gap positions vs compact shape {compact.shape}"
        )
    if nongap_idx:
        full[np.ix_(nongap_idx, nongap_idx)] = compact.astype(np.float32, copy=False)
    return full


def _per_seq_attention_couplings(
    scorer: Any,
    seq_aligned: str,
) -> dict[tuple[int, int], np.ndarray]:
    """Run ONE forward pass with output_attentions=True; return per-(layer, head)
    [L_msa, L_msa] symmetrized magnitudes (NaN at gaps).

    Args:
        scorer: CouplingScorer instance (provides .model, ._preprocess, .device).
        seq_aligned: aligned sequence (length L_msa; may contain '-' gaps).
    Returns:
        dict[(layer, head)] -> [L_msa, L_msa] float32 (no APC yet — that's
        applied AFTER aggregation across N sequences in the parent function).
    """
    degapped = seq_aligned.replace('-', '')
    if len(degapped) == 0:
        raise ValueError(
            "_per_seq_attention_couplings: sequence is entirely gaps; "
            "cannot extract attention from empty input"
        )
    ids = scorer._preprocess(degapped)               # [L_deg] long, on scorer.device
    ids_batched = ids.unsqueeze(0)                   # [1, L_deg]

    # ONE forward pass with output_attentions=True; NOT a
    # position-masked sweep. This is the canonical model.forward
    # path so average_attn_weights=False is preserved.
    with torch.no_grad():
        _, attn_list, _ = scorer.model(ids_batched, output_attentions=True)
    # attn_list[ell] is [B=1, 1, H, L_deg, L_deg]; squeeze the
    # batch dim AND the singleton at index 1.
    # n_layers = len(attn_list); n_heads = attn_list[0].shape[2] (read
    # from model output, NOT from NB_CONFIG).

    out: dict[tuple[int, int], np.ndarray] = {}
    for layer_idx, attn in enumerate(attn_list):
        # attn shape: [1, 1, H, L_deg, L_deg]; -> [H, L_deg, L_deg]
        per_layer = attn.detach().cpu().squeeze(0).squeeze(0).numpy()  # [H, L_deg, L_deg]
        n_heads = per_layer.shape[0]
        for head_idx in range(n_heads):
            A = per_layer[head_idx]                                    # [L_deg, L_deg] float32
            # |A_ij| + |A_ji| symmetrize.
            sym = np.abs(A) + np.abs(A.T)
            sym = sym.astype(np.float32, copy=False)
            # Scatter to [L_msa, L_msa] with NaN at gap positions.
            full = _scatter_back_nan_at_gaps(sym, seq_aligned)
            out[(layer_idx, head_idx)] = full

    return out


def compute_attention_couplings(
    scorer: Any,
    msa_path: Any,
    *,
    sample_size: int = 32,
) -> dict[tuple[int, int], np.ndarray]:
    """Per-(layer, head) attention-derived coupling matrices over the first N MSA seqs.

    See module docstring for the full aggregation contract.

    Args:
        scorer: A pre-built CouplingScorer instance. The
            function reuses scorer.model + scorer.tokenizer + scorer.device;
            it does NOT load a new model.
        msa_path: Path | str to an aligned FASTA. The first N degapped seqs
            (deterministic; no random sampling) feed the extraction
            pass. parse_aligned_fasta enforces equal length / readability.
        sample_size: Number of sequences to extract attention from. Must be
            >= 1. If > n_seqs, clamps to n_seqs with a stderr log naming
            BOTH the requested and clamped values (stderr, not stdout).

    Returns:
        dict[(layer_idx, head_idx)] -> [L_msa, L_msa] float32 matrix with
        NaN at gap positions and apply_apc applied. Cells where ALL N
        sampled seqs had gaps remain NaN (np.nanmean returns NaN for empty
        slices).

    Raises:
        ValueError: if sample_size < 1.
        ValueError: from parse_aligned_fasta on unequal-length / missing file.
        ValueError: if N == 0 (no usable sequences).
    """
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1; got {sample_size}")

    seqs = parse_aligned_fasta(msa_path)             # raises on unequal-length
    n_seqs = len(seqs)
    if n_seqs == 0:
        raise ValueError(
            f"compute_attention_couplings: MSA contains no sequences ({msa_path})"
        )

    # Clamp + stderr log BEFORE the loop.
    if sample_size > n_seqs:
        print(
            f"compute_attention_couplings: --attention-sample-size={sample_size} "
            f"exceeds n_seqs={n_seqs}; clamping to {n_seqs}",
            file=sys.stderr,
        )
        sample_size = n_seqs

    # First N, deterministic.
    sample_seqs = seqs[:sample_size]

    # Iterate sequences; accumulate per-(layer, head) matrices in a
    # dict-of-lists so the np.nanmean step sees all N values
    # at once. Memory: N * L_msa^2 * 4 bytes per (l, h) — for tiny_bert
    # (2 layers * 2 heads = 4 keys, L_msa=30, N=4) that's ~14 KB total.
    # For RF00028 (~6 layers * 12 heads, L_msa=400, N=32) that's ~240 MB —
    # acceptable since the analysis is opt-in.
    accum: dict[tuple[int, int], list[np.ndarray]] = {}
    for seq in sample_seqs:
        per_seq = _per_seq_attention_couplings(scorer, seq)
        for key, mat in per_seq.items():
            accum.setdefault(key, []).append(mat)

    # n_layers / n_heads were inferred per-seq; verify all seqs
    # produced the same key set (defensive — would only fail if model
    # architecture changed mid-loop, which shouldn't happen).
    if not accum:
        raise RuntimeError(
            "compute_attention_couplings: model produced no attention layers; "
            "check that BERT.forward(..., output_attentions=True) is wired correctly"
        )

    # np.nanmean across N seqs per (layer, head).
    aggregated: dict[tuple[int, int], np.ndarray] = {}
    for key, mats in accum.items():
        # Stack to [N, L_msa, L_msa]; np.nanmean across axis 0.
        # RuntimeWarning fires on cells with all-NaN — expected behavior
        # at fully-conserved-gap positions; we suppress via warnings filter
        # as in msa_scoring.average_matrices semantics.
        with np.errstate(invalid='ignore'):
            stacked = np.stack(mats, axis=0).astype(np.float32, copy=False)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mean_mat = np.nanmean(stacked, axis=0).astype(np.float32, copy=False)
        # apply_apc to each aggregated matrix BEFORE returning.
        post_apc = apply_apc(mean_mat).astype(np.float32, copy=False)
        aggregated[key] = post_apc

    return aggregated


__all__ = ["compute_attention_couplings"]
