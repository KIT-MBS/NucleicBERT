#!/usr/bin/env python
"""scripts/run_pairwise_analysis.py — end-to-end pairwise coupling analysis.

Runs any subset of {logprob, mutation, jsd, epistasis} MLM coupling methods on a
single RNA/DNA sequence via a pretrained BERT checkpoint, plus MI/pseudo-DCA
MSA baselines when --msa is provided, then writes .npy matrices and a
comparison_summary.json to --output-dir.

CLI:
    --method {logprob,mutation,jsd,epistasis,all}   required
    --checkpoint PATH                               required
    --msa PATH                                      optional (skip MI/DCA if omitted)
    --sequence SEQ_OR_PATH                          optional (raw string or FASTA path)
    --output-dir DIR                                default "."
    --top-k INT                                     default None -> runtime min(L, n_pairs)
    --device STR                                    default "cpu"
    --verbose                                       flag (stderr progress)

Silent on stdout by default. All progress/error messages go to stderr.
Checkpoint loading auto-detects Lightning .ckpt vs plain state dict.
Model architecture is hardcoded to NB_CONFIG.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from transformers import PreTrainedTokenizerFast

from nucleicbert.models.bert import BERT, NB_CONFIG  # NB_CONFIG is patchable by tests
from nucleicbert.coevolution import (
    CouplingScorer,
    MSABaselines,
    apply_apc,
    spearman_r,
    topk_overlap,
)
from nucleicbert.coevolution._checkpoint import load_state_dict_from_checkpoint
from nucleicbert.coevolution.comparison import resolve_top_k

# Tokenizer path anchored to the repo root (mirrors tests/conftest.py pattern).
# __file__ is scripts/run_pairwise_analysis.py; .parent.parent = repo root.
_TOKENIZER_PATH = (
    Path(__file__).parent.parent / "nucleicbert" / "tokenizers" / "noncoding_seqs.json"
)

# Methods that the MLM CouplingScorer provides. Order preserved in outputs.
_MLM_METHODS: tuple[str, ...] = ("logprob", "mutation", "jsd", "epistasis")


def _log(msg: str, verbose: bool) -> None:
    """Write a progress message to stderr when --verbose is set."""
    if verbose:
        print(msg, file=sys.stderr)


def _load_model(checkpoint_path: str, device: str) -> BERT:
    """Load BERT from a Lightning .ckpt or plain state-dict file.

    Fails loudly on unrecognized formats or key mismatch — no silent swallowing.
    """
    sd = load_state_dict_from_checkpoint(checkpoint_path, map_location=device)
    model = BERT(**NB_CONFIG)
    model.load_state_dict(sd)  # raises RuntimeError loudly on key mismatch
    return model.to(device).eval()


def _resolve_sequence(arg: str | None) -> str:
    """Return the raw sequence string from either a FASTA file path or a raw string.

    If arg is None, raises ValueError — caller must supply --sequence for MLM methods.
    If arg looks like an existing file, parses it as FASTA and returns the first sequence.
    Otherwise treats arg as a raw sequence string (uppercased here for consistency).
    """
    if arg is None:
        raise ValueError("--sequence is required for MLM coupling methods")
    p = Path(arg)
    if p.exists() and p.is_file():
        # Minimal single-sequence FASTA reader (Don't Hand-Roll §FASTA for --sequence).
        lines = p.read_text().splitlines()
        seq_lines: list[str] = []
        for line in lines:
            if line.startswith(">"):
                if seq_lines:
                    break  # first record only
                continue
            seq_lines.append(line.strip())
        seq = "".join(seq_lines).upper()
        if not seq:
            raise ValueError(f"FASTA file {arg} contained no sequence data")
        return seq
    # Raw sequence string.
    return str(arg).upper()


def _compute_mlm_matrix(
    method: str,
    scorer: CouplingScorer,
    seq: str,
    *,
    baseline_logits=None,
    double_masked_logits=None,
    substitution_logits=None,
) -> np.ndarray:
    """Dispatch to the requested CouplingScorer method. Returns [L, L] float32.

    Optional kwargs forward shared intermediates for cross-method caching when
    multiple methods run on the same seq. Each method ignores intermediates it
    does not consume.
    """
    if method == "logprob":
        return scorer.compute_logprob_influence(
            seq,
            double_masked_logits=double_masked_logits,
            baseline_logits=baseline_logits,
        )
    if method == "mutation":
        return scorer.compute_mutation_influence(
            seq,
            baseline_logits=baseline_logits,
            substitution_logits=substitution_logits,
        )
    if method == "jsd":
        return scorer.compute_jsd_coupling(
            seq,
            double_masked_logits=double_masked_logits,
            baseline_logits=baseline_logits,
        )
    if method == "epistasis":
        return scorer.compute_epistasis(
            seq,
            baseline_logits=baseline_logits,
            substitution_logits=substitution_logits,
        )
    raise ValueError(f"Unknown MLM method {method!r}")


def _build_shared_cache(
    scorer: CouplingScorer, seq: str, methods_to_run: tuple[str, ...], verbose: bool,
) -> dict[str, object]:
    """Precompute shared MLM intermediates when 2+ methods will run on this seq.

    Returns a dict with keys among ``baseline_logits``, ``double_masked_logits``,
    ``substitution_logits`` — each populated only when at least two methods
    consume it. Single-method runs return an empty dict (no caching).

    Cuts ``--method all`` from 12L to 5L forward passes (~58% saving).
    """
    cache: dict[str, object] = {}
    if len(methods_to_run) <= 1:
        return cache

    methods = set(methods_to_run)
    needs_baseline = bool(methods & {"logprob", "mutation", "jsd", "epistasis"})
    needs_double_masked = {"logprob", "jsd"}.issubset(methods)
    needs_substitution = {"mutation", "epistasis"}.issubset(methods)

    if not (needs_baseline or needs_double_masked or needs_substitution):
        return cache

    _log("Precomputing shared intermediates for cross-method caching...", verbose)
    ids = scorer._preprocess(seq)
    if needs_baseline:
        _log("  baseline_logits (L forwards)...", verbose)
        cache["baseline_logits"] = scorer._baseline_logits(ids)
    if needs_double_masked:
        _log("  double_masked_logits (L forwards)...", verbose)
        cache["double_masked_logits"] = scorer._double_masked_logits_all(ids)
    if needs_substitution:
        _log("  substitution_logits (3L forwards)...", verbose)
        cache["substitution_logits"] = scorer._substitution_logits_all(ids)
    return cache


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pairwise coupling analysis on an RNA/DNA sequence."
    )
    parser.add_argument(
        "--method",
        choices=["logprob", "mutation", "jsd", "epistasis", "all"],
        required=True,
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--msa", default=None,
        help="Aligned FASTA for MI/DCA baselines. If omitted, baselines are skipped.",
    )
    parser.add_argument(
        "--sequence", default=None,
        help="Raw sequence string OR path to a FASTA file (first record used).",
    )
    parser.add_argument("--output-dir", default=".", dest="output_dir")
    parser.add_argument(
        "--top-k", type=int, default=None, dest="top_k",
        help="Top-K comparison size. Default: min(L, n_pairs) from the matrix shape; "
             "explicit values must satisfy 1 <= k <= n_pairs.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _log(f"Loading model from {args.checkpoint} on device={args.device}", args.verbose)
    model = _load_model(args.checkpoint, args.device)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_TOKENIZER_PATH))
    scorer = CouplingScorer(model, tokenizer, device=args.device)

    seq = _resolve_sequence(args.sequence)
    _log(f"Using sequence of length {len(seq)}", args.verbose)

    # 1. Compute requested MLM matrices, apply APC, save as {method}_apc.npy.
    methods_to_run: tuple[str, ...] = (
        _MLM_METHODS if args.method == "all" else (args.method,)
    )
    shared_cache = _build_shared_cache(scorer, seq, methods_to_run, args.verbose)
    mlm_matrices: dict[str, np.ndarray] = {}
    for method in methods_to_run:
        _log(f"Computing {method}...", args.verbose)
        raw = _compute_mlm_matrix(method, scorer, seq, **shared_cache)
        corrected = apply_apc(raw).astype(np.float32)
        out_name = f"{method}_apc.npy"
        np.save(output_dir / out_name, corrected)
        mlm_matrices[f"{method}_apc"] = corrected
        _log(f"Saved {out_name}", args.verbose)

    # 2. Compute MSA baselines if --msa provided. MI has APC applied inside
    #    compute_mi (do NOT apply apply_apc again). DCA has no APC.
    mi_matrix: np.ndarray | None = None
    dca_matrix: np.ndarray | None = None
    if args.msa is not None:
        _log(f"Computing MSA baselines from {args.msa}...", args.verbose)
        baselines = MSABaselines(args.msa)
        mi_matrix = baselines.compute_mi().astype(np.float32)          # already APC'd
        dca_matrix = baselines.compute_pseudo_dca().astype(np.float32) # no APC
        np.save(output_dir / "mi_apc.npy", mi_matrix)
        np.save(output_dir / "dca.npy", dca_matrix)
        _log("Saved mi_apc.npy and dca.npy", args.verbose)

    # 3. Resolve top-K from the scored matrix shape, capped to the available
    #    upper-triangle pair count.
    any_matrix = next(iter(mlm_matrices.values()))
    L = int(any_matrix.shape[0])
    n_pairs = L * (L - 1) // 2
    k = resolve_top_k(n_pairs, args.top_k, default_length=L)

    # 4. Build comparison summary.
    # Check shape compatibility before comparing (MLM matrix shape may differ
    # from MSA matrix shape when query sequence length != MSA column count).
    shapes_compatible = (
        mi_matrix is not None
        and dca_matrix is not None
        and any_matrix.shape == mi_matrix.shape
    )
    if mi_matrix is not None and dca_matrix is not None and not shapes_compatible:
        print(
            f"WARNING: MLM matrix shape {any_matrix.shape} does not match "
            f"MSA matrix shape {mi_matrix.shape}; skipping comparisons.",
            file=sys.stderr,
        )

    results: dict[str, dict[str, float | None]] = {}
    for name, M in mlm_matrices.items():
        if shapes_compatible:
            results[name] = {
                "spearman_mi": float(spearman_r(M, mi_matrix)),
                "spearman_dca": float(spearman_r(M, dca_matrix)),
                "topk_mi": float(topk_overlap(M, mi_matrix, k)),
                "topk_dca": float(topk_overlap(M, dca_matrix, k)),
            }
        else:
            results[name] = {
                "spearman_mi": None,
                "spearman_dca": None,
                "topk_mi": None,
                "topk_dca": None,
            }

    summary = {
        "top_k": k,
        "msa_baselines": "computed" if args.msa is not None else None,
        "results": results,
    }
    summary_path = output_dir / "comparison_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    _log(f"Wrote {summary_path}", args.verbose)


if __name__ == "__main__":
    main()
