#!/usr/bin/env python
"""scripts/run_msa_visualization.py — end-to-end MSA coevolution visualization.

Wires the per-sequence MLM scoring engine (score_msa, average_matrices) and the
visualization library (plot_heatmaps, plot_distributions, plot_summary) into a
single command that consumes an aligned FASTA + a pretrained BERT checkpoint
and writes PNGs, CSV/JSON companions, and a machine-readable
visualization_summary.json to --output-dir.

CLI:
    --msa PATH                                required (single FASTA path)
    --checkpoint PATH                         required
    --contacts PATH                           optional (two-column TSV: i j, 0-indexed)
    --include-epistasis                       flag (adds epistasis to per-seq loop)
    --output-dir DIR                          default "."
    --top-k INT                               default None -> runtime min(L_eff, n_pairs)
    --device STR                              default "cpu"
    --verbose                                 flag (stderr progress)

Silent on stdout by default. All progress/error messages go to stderr.
Checkpoint loading auto-detects Lightning .ckpt vs plain state dict.
Model architecture is hardcoded to NB_CONFIG — tests monkeypatch this.
Multiple --msa flags raise explicitly.

visualization_summary.json structure (metrics-only):
    {
      "<method>": {
        "spearman_r":  {"mean": float, "std": float},
        "topk_overlap": {"mean": float, "std": float}
      },
      ...
    }
With --contacts each method entry additionally contains "precision_at_k": float.

Notes:
    * Single-family entry point. Under ``mpiexec -n >1`` this script raises
      RuntimeError at the top of ``main()`` — multi-rank MPI parallelism lives
      in ``scripts/run_pipeline.py``'s ``_run_analysis_phase`` (multi-family
      dispatch). Running this script under an MPI launcher for one alignment
      would have every rank concurrently writing the same cache / output and
      is therefore unsafe.
    * ``--baseline-cache DIR`` mirrors ``scripts/run_pipeline.py`` —
      the argument is ALWAYS a directory; the resolved cache file is
      ``{DIR}/baselines.npz``. No file-or-directory dual mode.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from transformers import PreTrainedTokenizerFast

from nucleicbert.models.bert import BERT, NB_CONFIG  # NB_CONFIG is patchable by tests
from nucleicbert.coevolution import CouplingScorer
from nucleicbert.coevolution._checkpoint import load_state_dict_from_checkpoint
# Shared sentinel-based argparse Actions,
# single-sourced with scripts/run_pipeline.py. The _cli helper module is
# torch-free by construction.
from nucleicbert.coevolution._cli import (
    _ExplicitDeviceAction,
    _ExplicitNullSeedAction,
    _ExplicitAttentionSampleSizeAction,
    _ExplicitNovelThresholdAction,
    _ExplicitViolinColorMarsAction,
)
# get_size ONLY for the single-family size>1 crash guard. _mpi is stdlib-only
# at import time — mpi4py stays unimported unless a launcher env var requests
# size>1. Plain-python invocations see zero cost.
from nucleicbert.coevolution._mpi import get_size

# Tokenizer path anchored to the repo root.
# __file__ is scripts/run_msa_visualization.py; .parent.parent = repo root.
_TOKENIZER_PATH = (
    Path(__file__).parent.parent / "nucleicbert" / "tokenizers" / "noncoding_seqs.json"
)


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


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end MSA coevolution visualization."
    )
    # Use action='append' so multiple --msa flags are collected — we then raise
    # the error explicitly rather than letting argparse silently overwrite.
    parser.add_argument(
        "--msa", action="append", required=True,
        help="Aligned FASTA path. Pass exactly once — multiple --msa is not supported in v1.1.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--contacts", default=None,
        help="Optional two-column TSV of known contact pairs (0-indexed i j).",
    )
    parser.add_argument(
        "--include-epistasis", action="store_true", dest="include_epistasis",
        help="Also compute epistasis matrices per sequence (expensive).",
    )
    parser.add_argument("--output-dir", default=".", dest="output_dir")
    parser.add_argument(
        "--top-k", type=int, default=None, dest="top_k",
        help="Top-K comparison size. Default: min(L_eff, n_pairs) per matrix; "
             "explicit values must satisfy 1 <= k <= n_pairs.",
    )
    # --device keeps the default "cpu"
    # for backward compatibility. The _ExplicitDeviceAction sentinel records
    # whether the user TYPED --device, so the mutex with --num-gpus can
    # distinguish "argparse filled in the default" from "user said --device cpu".
    parser.add_argument(
        "--device", default="cpu", action=_ExplicitDeviceAction,
        help="Device for single-device CouplingScorer. Mutually exclusive with --num-gpus.",
    )
    # Mirror scripts/run_pipeline.py's flags.
    parser.add_argument(
        "--num-gpus", dest="num_gpus", type=int, default=None,
        help="Number of GPUs for parallel MLM scoring. 0 == CPU fallback. "
             "Mutually exclusive with --device.",
    )
    parser.add_argument(
        "--batch-size", dest="batch_size", type=int, default=32,
        help="Per-device batch size for CouplingScorer (default: 32).",
    )
    # Three cache flags mirroring scripts/run_pipeline.py. The
    # --baseline-cache argument is ALWAYS a directory; the resolved cache
    # file is always {DIR}/baselines.npz. No file-or-directory dual mode,
    # consistent with run_pipeline.py.
    parser.add_argument(
        "--baseline-cache",
        dest="baseline_cache",
        type=Path,
        default=None,
        help=(
            "Override default baseline cache DIRECTORY "
            "(default: {output_dir}). The cache file is always "
            "{DIR}/baselines.npz — DIR semantics match "
            "scripts/run_pipeline.py."
        ),
    )
    parser.add_argument(
        "--no-cache",
        dest="no_cache",
        action="store_true",
        help="Skip BOTH read and write of the baseline cache.",
    )
    parser.add_argument(
        "--force-recompute",
        dest="force_recompute",
        action="store_true",
        help="Skip cache read but DO write. Refreshes a stale cache.",
    )
    parser.add_argument("--verbose", action="store_true")
    # Four flags -- null control + per-family plot knobs.
    parser.add_argument(
        "--shuffle-columns",
        dest="shuffle_columns",
        action="store_true",
        help=(
            "Enable dual-pass null-control mode. Runs the analysis "
            "twice: once on a column-shuffled copy of the MSA (writes sibling "
            "{output_dir}_null/ with full artifact set), once on the real MSA "
            "with a 'null (shuffled MSA)' trace overlaid on pr_roc.png."
        ),
    )
    parser.add_argument(
        "--null-seed",
        dest="null_seed",
        type=int,
        default=0,
        action=_ExplicitNullSeedAction,
        help=(
            "Integer seed for the deterministic column permutation used by "
            "--shuffle-columns. Default 0. parser.error if passed "
            "without --shuffle-columns."
        ),
    )
    parser.add_argument(
        "--calibration-bins",
        dest="calibration_bins",
        type=int,
        default=10,
        help=(
            "Number of equal-count bins for the calibration diagram. "
            "Default 10. Values < 2 raise parser.error."
        ),
    )
    parser.add_argument(
        "--methods",
        dest="methods",
        nargs="+",
        choices=["logprob", "mutation", "jsd"],
        default=["logprob", "jsd"],
        help="MLM coupling methods to compute per sequence. Default: "
             "'logprob jsd' ('mutation' adds a ~3·L² substitution sweep, "
             "about 4x slower on long families). Pass 'logprob mutation jsd' "
             "to also get the per-sequence mean-rank ensemble, which needs "
             "all three.",
    )
    parser.add_argument(
        "--apc-ablation-method",
        dest="apc_ablation_method",
        choices=["logprob", "mutation", "jsd", "all"],
        default="all",
        help=(
            "Which BERT method(s) to render APC-ablation plots for. "
            "Default 'all' emits one PNG per BERT method."
        ),
    )
    # Attention extraction CLI.
    parser.add_argument(
        "--attention-analysis",
        dest="attention_analysis",
        action="store_true",
        help=(
            "Enable attention-head coupling extraction. "
            "Adds ONE extra forward pass per sampled MSA sequence "
            "with output_attentions=True; emits attention_per_layer.png + "
            "companion CSV / _meta.json + attention_couplings.npz. Default "
            "off — output is bit-identical to a run without it when omitted."
        ),
    )
    parser.add_argument(
        "--attention-sample-size",
        dest="attention_sample_size",
        type=int,
        default=32,
        action=_ExplicitAttentionSampleSizeAction,
        help=(
            "Number of MSA sequences to extract attention from. "
            "Default 32 matches CouplingScorer.batch_size (one sweep == one "
            "batch on a single GPU). Values larger than n_seqs clamp inside "
            "compute_attention_couplings with a stderr log naming both. "
            "parser.error if passed without --attention-analysis."
        ),
    )
    # MARS training-similarity analysis flags.
    # --novel-threshold and --violin-color-mars are mutex-gated on --mars-index
    # below via sentinel actions (avoids the argparse-default trap).
    parser.add_argument(
        "--mars-index",
        dest="mars_index",
        type=Path,
        default=None,
        help="Path to MARS k-mer Jaccard index NPZ (built once via "
             "scripts/build_mars_index.py). When set, training_similarity.csv "
             "+ accuracy_vs_similarity.png triple are emitted per MSA.",
    )
    parser.add_argument(
        "--novel-threshold",
        dest="novel_threshold",
        type=float,
        default=0.3,
        action=_ExplicitNovelThresholdAction,
        help="Distance threshold (Jaccard, k=15) above which an MSA row is "
             "considered 'novel' relative to MARS. Default 0.3. Must be in "
             "(0.0, 1.0) exclusive. Requires --mars-index.",
    )
    parser.add_argument(
        "--violin-color-mars",
        dest="violin_color_mars",
        action=_ExplicitViolinColorMarsAction,
        help="When set, re-renders spearman_r.png and topk_overlap.png with "
             "viridis-coloured strip-plots overlaying the violins (each dot "
             "coloured by its MARS distance). Requires --mars-index.",
    )
    args = parser.parse_args(argv)

    # Enforce single --msa loudly.
    if len(args.msa) != 1:
        raise ValueError(
            "Multiple --msa arguments are not supported in v1.1. "
            "Pass a single combined FASTA file."
        )
    args.msa = args.msa[0]  # collapse list -> single string for downstream code

    # --num-gpus and --device are mutually exclusive. The sentinel
    # _device_explicit (set by _ExplicitDeviceAction) distinguishes "user typed
    # --device" from "argparse filled in the default 'cpu'".
    if args.num_gpus is not None and getattr(args, "_device_explicit", False):
        parser.error(
            "--num-gpus and --device are mutually exclusive (pass one or the other, not both)"
        )
    # Crash loudly on negative --num-gpus.
    if args.num_gpus is not None and args.num_gpus < 0:
        parser.error(f"--num-gpus must be >= 0, got {args.num_gpus}")

    if (args.apc_ablation_method != "all"
            and args.apc_ablation_method not in args.methods):
        parser.error(
            f"--apc-ablation-method {args.apc_ablation_method} requires that "
            f"method in --methods (got {' '.join(args.methods)})"
        )

    # --no-cache and --force-recompute are mutually exclusive.
    # Same parser.error idiom as the --num-gpus / --device mutex.
    if args.no_cache and args.force_recompute:
        parser.error(
            "--no-cache and --force-recompute are mutually exclusive"
        )

    # Crash-loudly validation for the null-control / plot flags and their
    # inter-dependencies. All firing paths use parser.error -> SystemExit(2),
    # consistent with the idioms above.

    # --calibration-bins floor.
    if args.calibration_bins < 2:
        parser.error(
            f"--calibration-bins must be >= 2 (got {args.calibration_bins})"
        )

    # Mutex: --null-seed default is 0, so value alone cannot tell "user
    # typed 0" from "argparse filled in the default". The sentinel
    # _null_seed_explicit (set by _ExplicitNullSeedAction.__call__ only
    # when --null-seed was passed on the CLI) gives us the exact signal.
    # Mirrors the _device_explicit sentinel above and is immune to
    # test-harness argv juggling.
    if getattr(args, "_null_seed_explicit", False) and not args.shuffle_columns:
        parser.error(
            "--null-seed requires --shuffle-columns"
        )

    # Mutex — --attention-sample-size requires --attention-analysis.
    # The _attention_sample_size_explicit sentinel (set by
    # _ExplicitAttentionSampleSizeAction.__call__ only when the flag was passed
    # on the CLI) gives us the exact "did the user type the flag" signal —
    # value-based comparison cannot distinguish argparse default 32 from a
    # user-typed 32. Mirrors the _null_seed_explicit / _device_explicit idioms
    # above.
    if getattr(args, "_attention_sample_size_explicit", False) and not args.attention_analysis:
        parser.error(
            "--attention-sample-size requires --attention-analysis"
        )
    # Defensive lower-bound (must be >= 1). Crash loudly.
    if args.attention_analysis and args.attention_sample_size < 1:
        parser.error(
            f"--attention-sample-size must be >= 1; got {args.attention_sample_size}"
        )

    # --novel-threshold mutex against --mars-index.
    # Sentinel _novel_threshold_explicit set by _ExplicitNovelThresholdAction
    # fires only when the user EXPLICITLY passed the flag.
    if getattr(args, "_novel_threshold_explicit", False) and args.mars_index is None:
        parser.error(
            "--novel-threshold requires --mars-index"
        )
    # --violin-color-mars mutex against --mars-index.
    if getattr(args, "_violin_color_mars_explicit", False) and args.mars_index is None:
        parser.error(
            "--violin-color-mars requires --mars-index"
        )
    # --novel-threshold range check (0.0, 1.0) exclusive.
    # Crash loudly; argparse type=float does not enforce bounds.
    if args.mars_index is not None and not (0.0 < args.novel_threshold < 1.0):
        parser.error(
            f"--novel-threshold must be in (0.0, 1.0) exclusive; "
            f"got {args.novel_threshold}"
        )

    # --shuffle-columns requires --contacts because the
    # PR/ROC null overlay has no positives without a contacts set. Fail at
    # the CLI boundary rather than deep inside analyze_family.
    if args.shuffle_columns and args.contacts is None:
        parser.error(
            "--shuffle-columns requires --contacts (PR/ROC null trace has no "
            "positives without contacts)"
        )

    # --shuffle-columns + contacts file must have at least one
    # content line. Zero-byte and header-only files fail later in analysis
    # with noisy tracebacks; the CLI boundary is the right place to crash.
    if args.shuffle_columns and args.contacts is not None:
        _contacts_path = Path(args.contacts)
        if not _contacts_path.exists() or _contacts_path.stat().st_size == 0:
            parser.error(
                f"--shuffle-columns requires a non-empty contacts file: "
                f"{_contacts_path} has no contact rows"
            )
        # Count content rows (non-blank, non-comment, with two tab-
        # separated fields whose first field parses as an integer).
        _content_rows = 0
        with _contacts_path.open() as _f:
            for _line in _f:
                _stripped = _line.strip()
                if not _stripped or _stripped.startswith("#"):
                    continue
                _parts = _stripped.split("\t")
                if len(_parts) < 2:
                    continue
                try:
                    int(_parts[0])
                    _content_rows += 1
                    break   # one data row is enough to pass validation
                except ValueError:
                    continue
        if _content_rows == 0:
            parser.error(
                f"--shuffle-columns requires a non-empty contacts file: "
                f"{_contacts_path} has no contact rows"
            )
    return args


def _resolve_cache_path(args: argparse.Namespace) -> Path | None:
    """Resolve the single-family baseline cache path. DIR semantics only.

    ``--baseline-cache`` is ALWAYS a directory, symmetric with
    ``scripts/run_pipeline.py``. The cache file is always
    ``{DIR}/baselines.npz`` — this helper has no file-or-directory
    branching.

    Rules:
      * ``--no-cache`` -> return ``None`` (MSABaselines skips both read
        and write).
      * Otherwise parent is ``args.baseline_cache`` (explicit override DIR)
        or ``args.output_dir`` (per-family default).
      * ``--force-recompute`` unlinks any pre-existing cache file at the
        resolved path before analyze_family runs, so the subsequent
        MSABaselines hook treats the slot as a miss and rewrites it.
    """
    if args.no_cache:
        return None
    parent = (
        Path(args.baseline_cache)
        if args.baseline_cache is not None
        else Path(args.output_dir)
    )
    cache_path = parent / "baselines.npz"
    if args.force_recompute and cache_path.exists():
        cache_path.unlink()
    return cache_path


def main() -> None:
    """Thin wrapper: parse args -> load model -> build scorer -> call analyze_family.

    The per-family analysis (Stages 1-7) lives in
    ``nucleicbert.coevolution.pipeline.analyze_family``. This main() does
    only Stage 0 (model/tokenizer/scorer construction) and delegates the
    per-family analysis to the library helper. The import of ``analyze_family`` is function-local to keep this module's
    import surface unchanged for tests that spec_from_file_location it.

    Single-family scope is enforced at
    the top of this function via a ``get_size() > 1`` crash guard. Running
    this script under ``mpiexec -n >1`` would have every rank concurrently
    write the same cache / output and is therefore unsafe — we crash loudly
    rather than silently producing duplicate work. Multi-rank
    MPI parallelism lives in ``scripts/run_pipeline.py``.
    """
    args = _parse_args()

    # Single-family scope crash guard. This MUST
    # run BEFORE any heavy work (model load, baseline compute, file I/O)
    # so a misconfigured launcher fails immediately with an actionable
    # message, not after wasting compute.
    if get_size() > 1:
        raise RuntimeError(
            f"scripts/run_msa_visualization.py is single-family scope "
            f"and unsafe under MPI size={get_size()}. Use "
            f"scripts/run_pipeline.py for multi-rank execution, OR drop "
            f"the mpiexec / srun launcher."
        )

    # Resolve the baseline cache path once and forward it to
    # analyze_family via the baselines_cache kwarg. --no-cache
    # returns None (skip both read and write); --force-recompute unlinks
    # any pre-existing cache file before analyze_family runs.
    baselines_cache_path = _resolve_cache_path(args)

    _log(f"Loading model from {args.checkpoint} on device={args.device}", args.verbose)
    model = _load_model(args.checkpoint, args.device)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(_TOKENIZER_PATH))
    scorer = CouplingScorer(
        model, tokenizer, device=args.device, batch_size=args.batch_size,
    )

    from nucleicbert.coevolution.pipeline import analyze_family

    # Map --apc-ablation-method {all,logprob,mutation,jsd} to
    # the apc_ablation_methods kwarg on analyze_family. "all" -> None
    # (pass-all default); explicit method -> single-element list.
    if args.apc_ablation_method == "all":
        apc_ablation_methods = None
    else:
        apc_ablation_methods = [args.apc_ablation_method]

    def _build_score_fn(msa_path_for_closure):
        """Build a score_fn closure for either the real or the shuffled MSA.

        Multi-GPU dispatch. Returns ``None`` when
        ``args.num_gpus`` is None/0 so analyze_family falls back to its
        internal single-device score_msa path. Dual-
        pass needs a PER-PASS closure so each pass captures the correct
        FASTA path.
        """
        if args.num_gpus is None or args.num_gpus < 1:
            return None
        from nucleicbert.coevolution.msa_scoring import score_msa_multi_gpu
        devices = [f"cuda:{g}" for g in range(args.num_gpus)]
        _log(
            f"score_msa_multi_gpu(devices={devices}, batch_size={args.batch_size})",
            args.verbose,
        )

        def _score_fn():
            return score_msa_multi_gpu(
                msa_path_for_closure,
                args.checkpoint,
                devices=devices,
                batch_size=args.batch_size,
                include_epistasis=args.include_epistasis,
                methods=tuple(args.methods),
            )
        return _score_fn

    if args.shuffle_columns:
        # Dual-pass orchestration (null control).
        from nucleicbert.coevolution.visualization_extras import (
            _write_shuffled_fasta,
        )
        null_output = Path(str(args.output_dir) + "_null")
        null_output.mkdir(parents=True, exist_ok=True)
        # Shuffled FASTA lives alongside its artifact set so it is
        # reproducible + self-contained.
        shuffled_msa = null_output / "shuffled.fasta"
        _write_shuffled_fasta(args.msa, shuffled_msa, seed=args.null_seed)
        _log(
            f"--shuffle-columns: wrote shuffled MSA to {shuffled_msa} "
            f"(seed={args.null_seed})",
            args.verbose,
        )

        # ISOLATED baseline cache for the shuffled
        # pass. The shuffled FASTA has a different SHA-256 content hash
        # so it would crash against the real cache's header validation.
        # Resolve a null-side cache path mirroring _resolve_cache_path
        # semantics: when --baseline-cache DIR is set, the null parent is
        # DIR_null/ (separate directory); otherwise the null parent is
        # null_output/ (the sibling dir itself). Either way, the two
        # passes NEVER share a cache file.
        if args.no_cache:
            null_cache = None
        else:
            null_cache_parent = (
                Path(str(args.baseline_cache) + "_null")
                if args.baseline_cache is not None
                else null_output
            )
            null_cache = null_cache_parent / "baselines.npz"
            if args.force_recompute and null_cache.exists():
                null_cache.unlink()

        _log("--shuffle-columns: running null pass...", args.verbose)
        null_score_fn = _build_score_fn(shuffled_msa)
        null_result = analyze_family(
            scorer,
            shuffled_msa,
            null_output,
            contacts_path=args.contacts,
            top_k=args.top_k,
            include_epistasis=args.include_epistasis,
            methods=tuple(args.methods),
            verbose=args.verbose,
            score_fn=null_score_fn,
            baselines_cache=null_cache,
            apc_ablation_methods=apc_ablation_methods,
            null_traces=None,
            calibration_bins=args.calibration_bins,
            shuffle_seed=args.null_seed,
            return_matrices=True,            # real-pass needs matrices
            # Null pass MUST NOT emit
            # attention artifacts; the credibility figure is pr_roc, not the
            # mechanism figure (run on real MSA only). Same discipline as
            # null_traces=None above.
            attention_analysis=False,
            # Null-side discipline.
            # The null pass MUST NOT emit MARS artifacts (the
            # shuffled MSA's MARS distance values are
            # scientifically meaningless). Mirrors
            # null_traces=None and attention_analysis=False.
            mars_index_path=None,
            mars_index=None,
            novel_threshold=args.novel_threshold,
            violin_color_mars=False,
        )
        # Structured-return access: null_result is
        # AnalyzeFamilyResult; null_result.matrices is AnalyzeFamilyMatrices
        # with public averaged_apc / mi_matrix / dca_matrix fields. NO
        # underscore-prefixed key lookup on the summary dict.
        assert null_result.matrices is not None, (
            "return_matrices=True must populate result.matrices"
        )

        # Null-overlay rationale:
        # The null overlay carries ONLY the shuffled-pass BERT-method
        # traces (logprob/mutation/jsd), NOT the shuffled-pass MI or DCA
        # traces, even though the column shuffle happens
        # BEFORE both BERT and baselines and therefore destroys
        # co-occurrence signal uniformly. Rationale: MI/DCA on a shuffled
        # MSA yield their theoretical baselines (near-zero coupling) by
        # construction -- they already have a meaningful reference (the
        # y=x / base-rate random line on the PR/ROC subplots). The
        # informative credibility question is 'Does the real-BERT trace
        # sit above its shuffled-BERT counterpart?' -- a fully-MLM-specific
        # null. Overlaying shuffled MI/DCA would just duplicate the random
        # baseline and crowd the figure.
        null_traces = {"averaged_apc": null_result.matrices.averaged_apc}

        _log(
            "--shuffle-columns: running real pass with null overlay...",
            args.verbose,
        )
        real_score_fn = _build_score_fn(args.msa)
        analyze_family(
            scorer,
            args.msa,
            args.output_dir,
            contacts_path=args.contacts,
            top_k=args.top_k,
            include_epistasis=args.include_epistasis,
            methods=tuple(args.methods),
            verbose=args.verbose,
            score_fn=real_score_fn,
            baselines_cache=baselines_cache_path,
            apc_ablation_methods=apc_ablation_methods,
            null_traces=null_traces,
            calibration_bins=args.calibration_bins,
            shuffle_seed=None,
            return_matrices=False,
            # Real pass forwards user's attention flag so the
            # mechanism figure lands in the REAL output dir only.
            attention_analysis=args.attention_analysis,
            attention_sample_size=args.attention_sample_size,
            # Real pass forwards user's MARS args.
            mars_index_path=args.mars_index,
            novel_threshold=args.novel_threshold,
            violin_color_mars=args.violin_color_mars,
            mars_index=None,
        )
    else:
        # Single-pass default path PLUS attention forwarding
        # (default off keeps outputs unchanged).
        real_score_fn = _build_score_fn(args.msa)
        analyze_family(
            scorer,
            args.msa,
            args.output_dir,
            contacts_path=args.contacts,
            top_k=args.top_k,
            include_epistasis=args.include_epistasis,
            methods=tuple(args.methods),
            verbose=args.verbose,
            score_fn=real_score_fn,
            baselines_cache=baselines_cache_path,
            apc_ablation_methods=apc_ablation_methods,
            calibration_bins=args.calibration_bins,
            attention_analysis=args.attention_analysis,
            attention_sample_size=args.attention_sample_size,
            # Single-pass forwards user's MARS args.
            mars_index_path=args.mars_index,
            novel_threshold=args.novel_threshold,
            violin_color_mars=args.violin_color_mars,
            mars_index=None,
        )


if __name__ == "__main__":
    main()
