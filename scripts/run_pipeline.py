#!/usr/bin/env python
"""scripts/run_pipeline.py — end-to-end NucleicBERT MSA coevolution pipeline.

Orchestrates download + prepare + analyze_family
over every family in a selected tier/accession scope.

CLI:
    --tier {small,medium,large}   Required unless --accession
    --accession RFxxxxx           Single-family override
    --checkpoint PATH             Required unless --download-only / --dry-run
    --output-dir DIR              Default "data/msas"; per-run results
    --msa-dir DIR                 Optional; where filtered MSAs / metadata /
                                  contacts live. Defaults to --output-dir
                                  (legacy single-dir layout). Set this to a
                                  stable per-tier path so login-node
                                  --download-only output can be reused across
                                  many compute-node --skip-download runs.
    --download-only               Stage 1 only, numpy-only (login node)
    --skip-download               Stage 2 only (compute node, pre-downloaded)
    --dry-run                     List families + runtime estimate, no execution
    --min-seqs INT                Overrides manifest filters.min_seqs
    --max-gap-frac FLOAT          Overrides manifest filters.max_gap_frac
    --max-sequences INT           Overrides manifest filters.max_sequences
    --top-k INT                   Default None -> runtime min(L_eff, n_pairs)
    --device STR                  Default "cpu"
    --include-epistasis           Flag
    --verbose                     Flag (stderr progress)

Silent on stdout by default; --dry-run writes listing to stdout; all
progress / errors go to stderr (SLURM-compatible).

Matplotlib backend set to Agg at import time so
headless SLURM nodes never hit a TclError on pyplot import.
"""
from __future__ import annotations

# Agg backend MUST be set before ANY pyplot import
# anywhere in the import graph. matplotlib is transitively imported by
# nucleicbert.coevolution.visualization which runs when the script imports
# pipeline.analyze_family at analysis time. Setting it here at top of the
# script — before any other import — future-proofs the guard.
import matplotlib  # noqa: E402
matplotlib.use("Agg")

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Top-level submodule imports bypass nucleicbert/coevolution/__init__.py
# which eagerly imports scorer (torch). These submodules are torch-free.
from nucleicbert.coevolution.download import (
    fetch_rfam_msa,
    stockholm_to_fasta,
    parse_ss_cons,
    load_tier_manifest,
)
from nucleicbert.coevolution.prepare import (
    filter_msa,
    compute_metadata,
    write_metadata,
)
# Shared sentinel-based argparse Actions,
# single-sourced across scripts/run_pipeline.py and
# scripts/run_msa_visualization.py. The helper module is deliberately
# torch-free so this import keeps the script torch-free at import time.
from nucleicbert.coevolution._cli import (
    _ExplicitDeviceAction,
    _ExplicitNullSeedAction,
    _ExplicitNovelThresholdAction,
)
# MPI helpers. These are torch-free AND
# mpi4py-free at module import — the lazy
# `_get_comm()` only pulls mpi4py when a launcher env var (OMPI_COMM_WORLD_SIZE /
# PMI_SIZE / SLURM_NTASKS) requests size>1. Plain `python scripts/run_pipeline.py`
# keeps mpi4py absent from sys.modules (runtime invariant
# enforced by tests/test_run_pipeline.py::test_script_import_does_not_pull_mpi4py).
from nucleicbert.coevolution._mpi import (
    get_rank, get_size, is_root, barrier,
    scatter_families, check_mpi_consistency, warn_if_oversubscribed,
    _launcher_size,
)


# Rough L estimates for dry-run runtime formula.
_DRY_RUN_L_ESTIMATES: dict[str, int] = {
    "RF00005": 70,    # tRNA
    "RF00001": 120,   # 5S rRNA
    "RF00028": 300,   # Group I intron
}
_DRY_RUN_DEFAULT_L: int = 150


def _log(msg: str, verbose: bool) -> None:
    """Write progress to stderr when --verbose."""
    if verbose:
        print(msg, file=sys.stderr)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end NucleicBERT MSA coevolution pipeline."
    )
    parser.add_argument("--tier", choices=["small", "medium", "large", "low_meff"], default=None)
    parser.add_argument("--accession", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", dest="output_dir", default="data/msas")
    parser.add_argument(
        "--msa-dir",
        dest="msa_dir",
        default=None,
        help=(
            "Directory holding per-family inputs (alignment.filtered.fasta, "
            "metadata.json, contacts.tsv, alignment.stk). Defaults to "
            "--output-dir (legacy combined layout). Use a stable per-tier "
            "path to predownload on a login node and reuse across many "
            "compute-node --skip-download runs."
        ),
    )
    parser.add_argument("--download-only", dest="download_only", action="store_true")
    parser.add_argument("--skip-download", dest="skip_download", action="store_true")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true")
    parser.add_argument("--min-seqs", dest="min_seqs", type=int, default=None)
    parser.add_argument("--max-gap-frac", dest="max_gap_frac", type=float, default=None)
    parser.add_argument("--max-sequences", dest="max_sequences", type=int, default=None)
    parser.add_argument(
        "--top-k",
        dest="top_k",
        type=int,
        default=None,
        help="Top-K comparison size. Default: min(L_eff, n_pairs) per matrix; "
             "explicit values must satisfy 1 <= k <= n_pairs.",
    )
    parser.add_argument(
        "--device", default="cpu", action=_ExplicitDeviceAction,
        help="Device for single-device CouplingScorer. Mutually exclusive with --num-gpus.",
    )
    parser.add_argument(
        "--num-gpus", dest="num_gpus", type=int, default=None,
        help="Number of GPUs for parallel MLM scoring. 0 == CPU fallback. "
             "Mutually exclusive with --device.",
    )
    parser.add_argument(
        "--batch-size", dest="batch_size", type=int, default=32,
        help="Per-device batch size for CouplingScorer (default: 32).",
    )
    # Baseline cache CLI surface (three flags). The cache file
    # layout itself is `{output_dir}/{accession}/baselines.npz`; this
    # block only wires the CLI overrides — path resolution lives in
    # `_resolve_cache_path` below.
    parser.add_argument(
        "--baseline-cache",
        dest="baseline_cache",
        type=Path,
        default=None,
        help=(
            "Override default baseline cache directory "
            "(default: {output_dir}/{accession}/baselines.npz per family). "
            "Shared caches across output directories are the primary use case."
        ),
    )
    parser.add_argument(
        "--no-cache",
        dest="no_cache",
        action="store_true",
        help="Skip BOTH read and write of the baseline cache. Forces fresh compute.",
    )
    parser.add_argument(
        "--force-recompute",
        dest="force_recompute",
        action="store_true",
        help="Skip cache read but DO write. Refreshes a stale cache.",
    )
    parser.add_argument("--include-epistasis", dest="include_epistasis", action="store_true")
    parser.add_argument(
        "--min-sep",
        dest="min_sep",
        type=int,
        default=6,
        help=(
            "Minimum sequence separation |i-j| for headline metrics "
            "(spearman_r, topk_overlap, precision_at_k) and the heatmap "
            "hit/miss overlay. Default: 6 (matches the 'short' band cutoff "
            "in precision_stratified). Pass 1 to reproduce pre-fix "
            "behaviour."
        ),
    )
    parser.add_argument(
        "--tf32",
        dest="tf32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable TF32 matmul in multi-GPU workers (default: on). "
            "Gives ~5-8× speedup on A100/H100 fp32 but output is not bit-identical "
            "to the single-device reference. Pass --no-tf32 to restore strict fp32 "
            "(required for the determinism tests)."
        ),
    )
    parser.add_argument("--verbose", action="store_true")
    # Boolean tier-level forward for --shuffle-columns.
    # The --help text contains the exact substring "dual-pass null control is deferred"
    # so callers grepping the help output for the deferral marker can
    # confirm the tier-level behavior is plumbing-only.
    parser.add_argument(
        "--shuffle-columns",
        dest="shuffle_columns",
        action="store_true",
        # The exact substring 'dual-pass null control is deferred'
        # must survive argparse's HelpFormatter text wrap. Putting it at the
        # START of the help string (rather than deep in a paragraph) keeps
        # it on a single line at the standard ~60-char HelpFormatter width
        # used by the default argparse.HelpFormatter. Test sentinel:
        # tests/test_run_pipeline.py::test_pipeline_shuffle_columns_help_mentions_deferred_dual_pass
        help=(
            "dual-pass null control is deferred: "
            "tier-level boolean forward. When set, each "
            "per-family analyze_family call is invoked with shuffle_seed="
            "args.null_seed for observability. Tier mode does NOT create "
            "sibling {accession}_null/ directories or a tier-level "
            "_aggregate_null/ rollup."
        ),
    )
    parser.add_argument(
        "--null-seed",
        dest="null_seed",
        type=int,
        default=0,
        action=_ExplicitNullSeedAction,
        help=(
            "Integer seed for the null-control mode (forwarded per family; "
            "default 0). parser.error if passed without --shuffle-columns."
        ),
    )
    # MARS training-similarity analysis flags.
    # NOTE: violin-color-mars is run_msa_visualization.py-only; not here.
    # --novel-threshold mutex on --mars-index via _ExplicitNovelThresholdAction
    # sentinel (avoids the argparse-default trap).
    parser.add_argument(
        "--mars-index",
        dest="mars_index",
        type=Path,
        default=None,
        help="Path to MARS k-mer Jaccard index NPZ (built once via "
             "scripts/build_mars_index.py). When set, training_similarity.csv "
             "is emitted per family AND _aggregate/novel_subset_metrics.csv "
             "is emitted at tier level.",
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
        "--save-per-seq-matrices",
        dest="save_per_seq_matrices",
        action="store_true",
        help="Write {output_dir}/{accession}/per_seq_couplings.npz per family "
             "with one [N, L_msa, L_msa] float32 array per MLM method "
             "(logprob/mutation/jsd, plus ensemble and/or epistasis when "
             "computed). NaN at gap positions; logprob/mutation/jsd/epistasis "
             "are pre-APC raw scatter-back outputs (apply_apc downstream if "
             "needed); ensemble is post-APC mean-rank by construction. "
             "Default off — only the averaged matrices feed the existing "
             "plots and visualization_summary.json.",
    )
    parser.add_argument(
        "--methods",
        dest="methods",
        nargs="+",
        choices=["logprob", "mutation", "jsd"],
        default=["logprob", "jsd"],
        help="MLM coupling methods to compute per sequence. Default: "
             "'logprob jsd' (drops the ~3·L² substitution-sweep cost of "
             "'mutation' for ≈4× speedup on long families; JSD is essentially "
             "free because it reuses the L² double-masked tensor cached for "
             "logprob). Pass 'logprob mutation jsd' to restore the legacy "
             "3-method behaviour and re-enable the per-seq mean-rank "
             "ensemble (ensemble requires all three).",
    )
    args = parser.parse_args(argv)

    # Mutex validation (crash loudly).
    if args.download_only and args.skip_download:
        parser.error("--download-only and --skip-download are mutually exclusive")
    if args.download_only and args.dry_run:
        parser.error("--download-only and --dry-run are mutually exclusive")
    if args.skip_download and args.dry_run:
        parser.error("--skip-download and --dry-run are mutually exclusive")
    if args.tier is None and args.accession is None:
        parser.error("one of --tier or --accession is required")
    if args.accession is not None and args.tier is None:
        # Use argparse-style error (crash loudly, consistent with the other flag checks).
        parser.error("--accession without --tier is not supported; please pass --tier")
    if args.checkpoint is None and not (args.download_only or args.dry_run):
        parser.error("--checkpoint is required unless --download-only or --dry-run")

    # --num-gpus and --device are mutually exclusive.
    # The sentinel _device_explicit (set by _ExplicitDeviceAction above)
    # distinguishes "user typed --device" from "argparse filled in the default
    # 'cpu'". Without the sentinel, omitting --device while passing --num-gpus
    # would still fail the mutex on the bare default — which is wrong.
    if args.num_gpus is not None and getattr(args, "_device_explicit", False):
        parser.error(
            "--num-gpus and --device are mutually exclusive (pass one or the other, not both)"
        )
    # Crash loudly on out-of-range --num-gpus.
    if args.num_gpus is not None and args.num_gpus < 0:
        parser.error(f"--num-gpus must be >= 0, got {args.num_gpus}")

    # --no-cache and --force-recompute are mutually exclusive.
    # --no-cache skips both read and write; --force-recompute skips read but
    # writes. Requesting both makes no sense; the error names BOTH flags.
    if args.no_cache and args.force_recompute:
        parser.error("--no-cache and --force-recompute are mutually exclusive")

    # --null-seed requires --shuffle-columns (mirrors
    # run_msa_visualization.py). Uses the _ExplicitNullSeedAction
    # sentinel (_null_seed_explicit) so the mutex fires only on EXPLICIT
    # --null-seed on the CLI, not on the default value 0.
    if getattr(args, "_null_seed_explicit", False) and not args.shuffle_columns:
        parser.error(
            "--null-seed requires --shuffle-columns"
        )

    # --novel-threshold mutex against --mars-index.
    # Sentinel _novel_threshold_explicit set by _ExplicitNovelThresholdAction
    # fires only when the user EXPLICITLY passed the flag.
    if getattr(args, "_novel_threshold_explicit", False) and args.mars_index is None:
        parser.error(
            "--novel-threshold requires --mars-index"
        )
    # --novel-threshold range check (0.0, 1.0) exclusive.
    if args.mars_index is not None and not (0.0 < args.novel_threshold < 1.0):
        parser.error(
            f"--novel-threshold must be in (0.0, 1.0) exclusive; "
            f"got {args.novel_threshold}"
        )

    # Multi-rank MPI × --num-gpus > 1 is
    # not supported — MPI dispatch is CPU-only per-family; each
    # rank spawning --num-gpus workers would claim all CUDA devices on the
    # node, causing contention. Crash loudly instead of silently misbehaving.
    # Use max(launcher-hinted size, get_size()) so the mutex fires on BOTH
    # (a) real mpiexec launches (get_size() > 1) AND (b) launcher env vars
    # set without a real launcher (the test harness uses OMPI_COMM_WORLD_SIZE
    # to simulate multi-rank without spawning). Both keep mpi4py lazily
    # imported: get_size() routes through _mpi._get_comm() which only pulls
    # mpi4py when a launcher env var actually requests size>1.
    # This mutex inspects get_size() against num_gpus.
    _effective_mpi_size = max(get_size(), _launcher_size() or 1)
    if _effective_mpi_size > 1 and getattr(args, "num_gpus", None) not in (None, 1):
        parser.error(
            f"multi-rank MPI (size={_effective_mpi_size}) and --num-gpus "
            f"({args.num_gpus}) > 1 cannot be combined. "
            f"MPI is CPU-only per-family dispatch; use "
            f"--num-gpus 1 under MPI or drop the mpiexec / srun launcher "
            f"to use --num-gpus > 1 on a single rank."
        )
    return args


def _resolve_msa_dir(args: argparse.Namespace) -> Path:
    """Return the directory holding per-family MSA inputs.

    Defaults to ``--output-dir`` when ``--msa-dir`` is unset so the legacy
    single-dir layout (download + results in the same tree) keeps working.
    Setting ``--msa-dir`` decouples downloads (stable, reusable) from per-run
    results (timestamped) — required on HPC clusters where compute nodes have
    no internet and only the login node can run the download phase.
    """
    return Path(args.msa_dir) if args.msa_dir is not None else Path(args.output_dir)


def _resolve_cache_path(entry: dict, args: argparse.Namespace) -> Path | None:
    """Resolve the per-family ``baselines.npz`` cache path for this invocation.

    Semantics:
      * Default: ``{msa_dir}/{accession}/baselines.npz`` — baselines are a
        deterministic function of the filtered MSA, so the cache lives next to
        its input. When ``--msa-dir`` is unset this collapses to
        ``{output_dir}/{accession}/baselines.npz`` (legacy default).
      * ``--baseline-cache DIR`` overrides the parent directory.
      * ``--no-cache``: return ``None`` so ``MSABaselines`` skips cache entirely
        (neither reads nor writes).
      * ``--force-recompute``: unlink any existing cache file here BEFORE the
        downstream ``baselines_cache.save()`` writes a fresh one. Caller passes
        the returned path to ``analyze_family(..., baselines_cache=...)``.
    """
    if args.no_cache:
        return None
    parent = (
        Path(args.baseline_cache)
        if args.baseline_cache is not None
        else _resolve_msa_dir(args)
    )
    cache_path = parent / entry["accession"] / "baselines.npz"
    if args.force_recompute and cache_path.exists():
        cache_path.unlink()
    return cache_path


def _resolve_entries(args: argparse.Namespace) -> list[dict]:
    """Resolve the list of family entries to iterate based on --tier / --accession.

    Precondition: _parse_args has already rejected `--accession without --tier`
    via parser.error, so args.tier is guaranteed non-None here.
    """
    tier_entries = load_tier_manifest(args.tier)
    if args.accession is not None:
        matching = [e for e in tier_entries if e["accession"] == args.accession]
        if not matching:
            known = [e["accession"] for e in tier_entries]
            raise ValueError(
                f"--accession {args.accession!r} not in --tier {args.tier!r} manifest; "
                f"known accessions: {known}"
            )
        return matching
    return tier_entries


def _resolve_filter_kwargs(entry: dict, args: argparse.Namespace) -> dict:
    """Merge manifest filters sub-object with CLI overrides (any non-None CLI wins)."""
    filters = dict(entry["filters"])
    if args.min_seqs is not None:
        filters["min_seqs"] = args.min_seqs
    if args.max_gap_frac is not None:
        filters["max_gap_frac"] = args.max_gap_frac
    if args.max_sequences is not None:
        filters["max_sequences"] = args.max_sequences
    return filters


def _write_contacts_tsv(
    pairs: list[tuple[int, int]],
    target: Path,
    family: str,
    verbose: bool,
) -> Path:
    """Atomic write of 0-indexed two-column TSV (header-less); zero-byte when pairs is empty.

    Byte-compatible with nucleicbert/coevolution/pipeline.py:_parse_contacts and
    scripts/run_msa_visualization.py's identical helper.
    """
    target = Path(target)
    part = target.with_suffix(target.suffix + ".tmp.tsv")
    if pairs:
        with open(part, "w") as f:
            for i, j in pairs:
                f.write(f"{int(i)}\t{int(j)}\n")
    else:
        # Write zero-byte file; Stage 2 will treat as "no contacts".
        part.write_bytes(b"")
        sys.stderr.write(
            f"_write_contacts_tsv: {family}: no SS_cons contacts; zero-byte contacts.tsv written\n"
        )
    # Atomic rename.
    try:
        part.replace(target)
    except BaseException:
        try:
            part.unlink()
        except FileNotFoundError:
            pass
        raise
    return target


def _remap_contacts_through_keep_mask(
    pairs: list[tuple[int, int]],
    keep: np.ndarray,
    accession: str,
    verbose: bool,
) -> list[tuple[int, int]]:
    """Remap 0-indexed contact pairs from pre-filter to post-filter column space.

    ``parse_ss_cons`` emits pairs in the coordinate system of the raw FASTA
    (post-Stockholm-strip). ``filter_msa`` drops additional gap-heavy columns
    and returns a length-``L_raw`` boolean ``keep`` mask. Without remapping,
    contacts that reference surviving columns land at the wrong indices in the
    filtered MSA, and contacts that reference dropped columns sit outside the
    coupling matrix entirely — which is why downstream precision@K collapses
    to zero and the heatmap overlays miss (observed on RF00005 2026-04-22).

    This helper builds ``old_to_new = np.cumsum(keep) - 1``, drops any pair
    whose endpoint was filtered out, and returns the remapped list. Mirrors
    the aggregate-stderr-warning pattern from ``parse_ss_cons`` for dropped
    pairs so the emission stays quiet in the common case.
    """
    if not pairs:
        return []
    old_to_new = np.cumsum(keep) - 1
    remapped: list[tuple[int, int]] = []
    dropped = 0
    for i, j in pairs:
        if keep[i] and keep[j]:
            remapped.append((int(old_to_new[i]), int(old_to_new[j])))
        else:
            dropped += 1
    if dropped and verbose:
        sys.stderr.write(
            f"[{accession}] filter_msa keep-mask dropped {dropped} of "
            f"{len(pairs)} contact pairs referencing gap-filtered columns\n"
        )
    return remapped


def _run_download_phase(entries: list[dict], args: argparse.Namespace) -> None:
    """Stage 1 per family: fetch -> stockholm_to_fasta -> filter -> remap+write contacts -> metadata.

    Order: ``filter_msa`` runs BEFORE ``_write_contacts_tsv`` so we have the
    post-filter column keep mask in hand and can remap contact indices into
    the same coordinate system as ``alignment.filtered.fasta``. Any other
    order ships coordinate-mismatched contacts.tsv files (see
    _remap_contacts_through_keep_mask docstring).

    Rank-0-only. Non-root ranks skip the download body entirely
    (the shared filesystem makes rank-0's artifacts visible to every rank).
    Every rank then calls ``barrier()`` so non-root ranks do not proceed to
    analysis before rank 0 has finished writing Stockholm / FASTA / contacts /
    metadata. In size==1 (plain python) the barrier is a no-op.
    """
    # Rank-0 only — shared FS makes the artifacts visible to all ranks.
    if is_root():
        msa_dir = _resolve_msa_dir(args)
        for entry in entries:
            accession = entry["accession"]
            family_dir = msa_dir / accession
            family_dir.mkdir(parents=True, exist_ok=True)
            _log(f"[{accession}] fetch_rfam_msa", args.verbose)
            stk = fetch_rfam_msa(accession, msa_dir, msa_type=entry["msa_type"])
            _log(f"[{accession}] stockholm_to_fasta", args.verbose)
            fasta, kept_cols = stockholm_to_fasta(stk)
            _log(f"[{accession}] parse_ss_cons", args.verbose)
            pairs = parse_ss_cons(stk, kept_cols=kept_cols)
            filters_kwargs = _resolve_filter_kwargs(entry, args)
            _log(f"[{accession}] filter_msa(**{filters_kwargs})", args.verbose)
            filtered, keep_mask = filter_msa(fasta, family_name=accession, **filters_kwargs)
            remapped_pairs = _remap_contacts_through_keep_mask(
                pairs, keep_mask, accession, args.verbose,
            )
            _write_contacts_tsv(remapped_pairs, family_dir / "contacts.tsv", accession, args.verbose)
            _log(f"[{accession}] compute_metadata + write_metadata", args.verbose)
            meta = compute_metadata(fasta, filtered, filters=filters_kwargs)
            write_metadata(meta, family_dir / "metadata.json")
    # Collective barrier so non-root ranks do not proceed to analysis
    # before rank 0 has finished writing its shared-FS artifacts. No-op in
    # size==1 per _mpi.barrier degenerate fallback.
    barrier()


def _run_dry_run(entries: list[dict], args: argparse.Namespace) -> None:
    """List families + crude runtime estimate on stdout. No HTTP, no torch, no disk."""
    print("accession\tdescription\texpected_n_seqs\testimated_runtime_s")
    for entry in entries:
        acc = entry["accession"]
        n = min(entry["expected_n_seqs"], entry["filters"]["max_sequences"])
        L = _DRY_RUN_L_ESTIMATES.get(acc, _DRY_RUN_DEFAULT_L)
        est = 0.5 * n * L * L / 1000.0
        print(f"{acc}\t{entry['description']}\t{n}\t{est:.1f}")


def _run_analysis_phase(entries: list[dict], args: argparse.Namespace) -> None:
    """Stage 0 model load + Stage 2 per-family analyze_family call.

    ALL torch / transformers / nucleicbert.models.bert / coevolution.scorer /
    coevolution.pipeline imports are function-local so the module-level
    import surface of scripts/run_pipeline.py stays torch-free for
    --download-only and --dry-run (login-node safe).

    Stage 0 runs exactly once per pipeline invocation PER NON-EMPTY RANK.
    The scorer is reused across every family's
    analyze_family call on this rank. Per family on this rank:
      1. Validate that alignment.filtered.fasta + metadata.json exist — crash
         loudly with a family-named FileNotFoundError if missing.
      2. Auto-forward contacts.tsv via a size check — non-empty -> pass the
         concrete path; zero-byte OR absent -> pass None.
      3. Call analyze_family with the (scorer, msa_path, output_dir, contacts_path,
         top_k, include_epistasis, verbose, score_fn, baselines_cache)
         signature.

    MPI dispatch:
      * ``check_mpi_consistency()`` at entry crashes loudly if the launcher's
        world-size hint disagrees with ``COMM_WORLD.Get_size()``.
      * Rank 0 calls ``warn_if_oversubscribed()`` once.
      * ``scatter_families(entries)`` returns this rank's round-robin slice.
      * EMPTY-RANK PROTOCOL: when ``size > len(entries)``
        some ranks have an empty slice. They MUST still participate in every
        collective (barrier + gather) — otherwise non-empty ranks hang waiting.
        Empty ranks skip the Stage-0 model load, then
        barrier(), then ``MPI.COMM_WORLD.gather([], root=0)`` under size>1,
        then return.
      * Non-empty ranks run Stage-0 + the per-family loop, then barrier(),
        then (under size>1) ``MPI.COMM_WORLD.gather(per_rank_summaries, root=0)``.
        Rank 0 flattens all gathered lists for the final aggregate view.
      * In size==1 (plain python) scatter returns the full list, barrier is a
        no-op, and gather is skipped — behavior is identical to a
        non-MPI run.
    """
    # When running under real mpiexec
    # (size > 1), install a sys.excepthook that calls MPI.COMM_WORLD.Abort
    # on any uncaught exception. Without this, a RuntimeError on one rank
    # (e.g. check_mpi_consistency misconfig, NB_RANK_CRASH_SENTINEL
    # test hook, FileNotFoundError on missing --skip-download artifacts)
    # leaves the other ranks waiting forever at the next collective —
    # OpenMPI 4.1.2 does NOT auto-abort peers when a sibling exits
    # non-zero via an uncaught Python exception. mpi4py does not install
    # this hook itself; crashing loudly requires it
    # so users get a non-zero returncode instead of a hang.
    if get_size() > 1:
        import traceback as _tb
        from mpi4py import MPI as _MPI  # function-local — safe under size>1

        def _mpi_excepthook(exc_type, exc_val, exc_tb):
            _tb.print_exception(exc_type, exc_val, exc_tb)
            sys.stderr.flush()
            _MPI.COMM_WORLD.Abort(1)

        sys.excepthook = _mpi_excepthook

    # Crash loudly on launcher vs COMM_WORLD mismatch before any work.
    check_mpi_consistency()

    # Warn once on rank 0 when OMP * size > cpu_count.
    if is_root():
        warn_if_oversubscribed()

    # Partition across ranks. size==1 returns the full list.
    my_entries = scatter_families(entries)

    # Test-only hook — subprocess-safe env-var injection.
    # NB_RANK_CRASH_SENTINEL=<rank> triggers a controlled RuntimeError
    # from the named rank so tests/coevolution/test_mpi_integration.py
    # can verify rank-abort propagation (mpiexec non-zero exit when a
    # peer raises). Matches the sentinel_raise pattern in msa_scoring.
    # Placed AFTER mpi-consistency + scatter but BEFORE the empty-rank
    # branch so even empty-rank crashes are exercisable.
    #
    # Under real mpiexec (get_size() > 1), OpenMPI 4.1.2 does NOT auto-abort
    # peer ranks when one rank exits non-zero via an uncaught Python
    # exception (the other rank hangs waiting on its next collective).
    # So the sentinel explicitly calls MPI.COMM_WORLD.Abort(1) to force the
    # whole job to exit non-zero — the semantics the test verifies.
    # In size==1 (no launcher), get_size()==1
    # so mpi4py is never imported and the plain RuntimeError is raised.
    _crash_rank = os.environ.get("NB_RANK_CRASH_SENTINEL")
    if _crash_rank is not None and int(_crash_rank) == get_rank():
        if get_size() > 1:
            from mpi4py import MPI  # function-local — safe under size>1
            sys.stderr.write(
                f"NB_RANK_CRASH_SENTINEL triggered on rank {get_rank()}\n"
            )
            sys.stderr.flush()
            MPI.COMM_WORLD.Abort(1)
        raise RuntimeError(
            f"NB_RANK_CRASH_SENTINEL triggered on rank {get_rank()}"
        )

    # Ranks with empty slice
    # (size > len(entries)) short-circuit BEFORE Stage-0 torch / model
    # load. They MUST still participate in the post-analysis collectives
    # (barrier + gather) — otherwise non-empty ranks that call gather()
    # will hang waiting for empty ranks that returned early.
    if not my_entries:
        barrier()
        if get_size() > 1:
            # Pass empty payload so the collective
            # completes for all ranks regardless of my_entries. Function-local
            # `from mpi4py import MPI` is safe under size>1 — the launcher
            # already requested multi-rank and _mpi._get_comm() has
            # pulled mpi4py into sys.modules by the time we reach here.
            from mpi4py import MPI
            MPI.COMM_WORLD.gather([], root=0)
        return

    # Function-local torch-requiring imports. These must NOT be hoisted.
    # Only non-empty ranks reach here (empty-rank short-circuit above).
    from transformers import PreTrainedTokenizerFast
    from nucleicbert.models.bert import BERT, NB_CONFIG
    from nucleicbert.coevolution._checkpoint import load_state_dict_from_checkpoint
    from nucleicbert.coevolution.scorer import CouplingScorer
    from nucleicbert.coevolution.pipeline import analyze_family

    tokenizer_path = (
        Path(__file__).resolve().parent.parent
        / "nucleicbert" / "tokenizers" / "noncoding_seqs.json"
    )

    # Stage 0: load checkpoint once per NON-EMPTY rank per pipeline run.
    # Every non-empty rank loads its own scorer — simpler than IPC,
    # checkpoint is small, HPC disk cache makes N-way reads cheap.
    _log(
        f"[stage-0 rank={get_rank()}] loading checkpoint {args.checkpoint} on device={args.device}",
        args.verbose,
    )
    state_dict = load_state_dict_from_checkpoint(args.checkpoint, map_location=args.device)
    # Test-only hook — subprocess-visible NB_CONFIG
    # override for mpiexec-gated integration tests. When
    # ``NB_CONFIG_OVERRIDE`` env var points at a JSON file with a tiny BERT
    # config, use it instead of the default ``NB_CONFIG``. Matches the
    # NB_TIER_MANIFEST_OVERRIDE / NB_RANK_CRASH_SENTINEL subprocess-visible
    # pattern — in-process monkeypatches on
    # ``nucleicbert.models.bert.NB_CONFIG`` do not cross mpiexec child
    # process boundaries. Not documented in --help; used exclusively from
    # tests/coevolution/test_mpi_integration.py to size Stage-0 model
    # loading down to the test fixture's tiny architecture.
    _nb_config_override_path = os.environ.get("NB_CONFIG_OVERRIDE")
    if _nb_config_override_path:
        _nb_config = json.loads(Path(_nb_config_override_path).read_text())
    else:
        _nb_config = NB_CONFIG
    model = BERT(**_nb_config)
    model.load_state_dict(state_dict)
    model.to(args.device).eval()
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path))
    scorer = CouplingScorer(
        model, tokenizer, device=args.device, batch_size=args.batch_size,
    )

    # Per-rank MARS index load (one-time per rank).
    # When --mars-index is None, mars_index_handle stays None and the
    # per-family analyze_family Stage 6.7 short-circuits. When set, every
    # rank loads the same NPZ from disk — bounded memory cost (12-18 GB
    # per rank for the real 22M-seq MARS corpus is the expected
    # memory floor; --max-sequences flag on build_mars_index.py
    # provides the dev-iteration / CI fallback).
    mars_index_handle = None
    if args.mars_index is not None:
        from nucleicbert.coevolution.mars_index import load as _mars_load
        mars_index_handle = _mars_load(args.mars_index)
        _log(
            f"[mars] rank loaded mars_index from {args.mars_index} "
            f"(n_seqs={mars_index_handle['_meta']['n_seqs']}, "
            f"k={mars_index_handle['_meta']['k']})",
            args.verbose,
        )

    # Stage 2: per-family analyze_family call. Loops over this rank's
    # slice only (scatter_families) — the full-entries loop is a single-
    # rank size==1 degenerate case.
    #
    # MSA inputs (filtered FASTA / metadata / contacts) live under ``msa_dir``;
    # per-run results (scores, plots, summary JSON) are written under
    # ``output_dir``. When ``--msa-dir`` is unset both collapse to the same
    # path (legacy single-dir layout).
    output_dir = Path(args.output_dir)
    msa_dir = _resolve_msa_dir(args)
    per_rank_summaries: list[dict] = []
    for entry in my_entries:
        accession = entry["accession"]
        msa_family_dir = msa_dir / accession
        family_dir = output_dir / accession
        family_dir.mkdir(parents=True, exist_ok=True)
        filtered = msa_family_dir / "alignment.filtered.fasta"
        meta = msa_family_dir / "metadata.json"

        # Crash loudly when --skip-download prerequisites are missing.
        # Filtered FASTA is checked first because Stage 2 operates on the
        # aligned sequences; metadata.json carries the provenance record.
        if not filtered.exists():
            raise FileNotFoundError(
                f"[{accession}] --skip-download requires {filtered} but it is missing"
            )
        if not meta.exists():
            raise FileNotFoundError(
                f"[{accession}] --skip-download requires {meta} but it is missing"
            )

        # When msa_dir != output_dir, mirror metadata.json into the per-run
        # family dir so build_aggregate_summary (which walks output_dir) finds
        # it alongside analyze_family's visualization_summary.json. Symlink
        # keeps the per-run dir tied to the source-of-truth filtered MSA.
        if msa_family_dir.resolve() != family_dir.resolve():
            out_meta = family_dir / "metadata.json"
            if out_meta.is_symlink() or out_meta.exists():
                out_meta.unlink()
            out_meta.symlink_to(meta.resolve())

        # Auto-forward contacts.tsv only when it exists AND is
        # non-empty. The zero-byte convention is the download stage's way of recording
        # "family has no SS_cons contacts" without a sentinel file-absence.
        contacts_tsv = msa_family_dir / "contacts.tsv"
        if contacts_tsv.exists() and contacts_tsv.stat().st_size > 0:
            contacts_path = contacts_tsv
        else:
            contacts_path = None

        # Resolve per-family baselines.npz cache path.
        # --no-cache returns None (cache disabled); --force-recompute unlinks
        # any existing file here so the downstream baselines_cache.save()
        # writes a fresh copy; --baseline-cache DIR overrides the parent dir.
        baselines_cache_path = _resolve_cache_path(entry, args)

        # Multi-GPU dispatch — build a score_fn closure that calls
        # score_msa_multi_gpu in parallel. When args.num_gpus is None or 0,
        # score_fn stays None and analyze_family falls back to its internal
        # single-device score_msa path.
        # Note: parent_num_threads (BLAS-determinism control) is
        # captured INSIDE score_msa_multi_gpu itself via torch.get_num_threads()
        # in the parent process — the caller does not need to pass it.
        score_fn = None
        if args.num_gpus is not None and args.num_gpus >= 1:
            # FUNCTION-LOCAL import: scripts/run_pipeline.py must
            # stay torch-free at module top. This import only executes inside
            # the multi-GPU branch — never on the --download-only path nor on
            # the single-device --num-gpus 0 / --device fallback.
            from nucleicbert.coevolution.msa_scoring import score_msa_multi_gpu
            devices = [f"cuda:{g}" for g in range(args.num_gpus)]
            _log(
                f"[{accession}] score_msa_multi_gpu(devices={devices}, "
                f"batch_size={args.batch_size})",
                args.verbose,
            )

            # Closure captures filtered / args — evaluated lazily inside analyze_family.
            def score_fn():
                return score_msa_multi_gpu(
                    filtered,
                    args.checkpoint,
                    devices=devices,
                    batch_size=args.batch_size,
                    include_epistasis=args.include_epistasis,
                    tf32=args.tf32,
                    methods=tuple(args.methods),
                )

        _log(
            f"[{accession}] analyze_family(contacts_path={contacts_path}, "
            f"baselines_cache={baselines_cache_path})",
            args.verbose,
        )
        summary = analyze_family(
            scorer,
            filtered,
            family_dir,
            contacts_path=contacts_path,
            top_k=args.top_k,
            include_epistasis=args.include_epistasis,
            min_sep=args.min_sep,
            verbose=args.verbose,
            score_fn=score_fn,
            baselines_cache=baselines_cache_path,
            methods=tuple(args.methods),
            # Boolean tier-level forward. When
            # --shuffle-columns is set, plumb args.null_seed through as
            # shuffle_seed for observability. Tier mode does NOT produce
            # per-family sibling {accession}_null/ dirs or a
            # _aggregate_null/ rollup in tier mode (deferred -- see
            # --help text on --shuffle-columns).
            shuffle_seed=(args.null_seed if args.shuffle_columns else None),
            # Forward per-rank mars_index_handle.
            # mars_index_path=None: handle takes precedence (avoids
            # reloading the multi-GB NPZ once per family in tier loops).
            mars_index_path=None,   # handle takes precedence
            mars_index=mars_index_handle,
            novel_threshold=args.novel_threshold,
            violin_color_mars=False,   # NEVER on run_pipeline.py
            attention_analysis=True,
            save_per_seq_matrices=args.save_per_seq_matrices,
        )
        per_rank_summaries.append({"accession": accession, "summary": summary})

    # Post-analysis barrier — all ranks sync before rank-0 aggregates.
    # No-op in size==1 per _mpi.barrier degenerate fallback.
    barrier()

    # Gather per-rank summary
    # lists to rank 0 using lowercase `.gather` (tiny JSON-able payloads).
    # ALL non-empty ranks call gather — paired with the empty-rank gather([])
    # above, the collective completes for every rank regardless of whether
    # size > len(entries). Rank 0 flattens the list-of-lists for downstream
    # aggregate viewing (individual family visualization_summary.json files
    # are already written per-family by analyze_family itself).
    if get_size() > 1:
        from mpi4py import MPI  # function-local — safe under size>1
        all_rank_lists = MPI.COMM_WORLD.gather(per_rank_summaries, root=0)
        if is_root():
            # Some per-rank lists may be [] from empty ranks — flatten them all.
            all_summaries = [item for rl in all_rank_lists for item in rl]
            _log(
                f"[summary] aggregated {len(all_summaries)} family summaries "
                f"across {get_size()} ranks",
                args.verbose,
            )

    # Tier-level aggregate on rank 0. Sibling to the
    # `if get_size() > 1:` block above (NOT nested inside it) so single-node
    # size==1 plain-python runs ALSO write _aggregate/summary.csv via the
    # degenerate-fallback `is_root() == True` semantics in _mpi.py.
    # Nesting this inside `if get_size() > 1:` would
    # silently break the most common workflow (single-node tier runs).
    # Also writes build_precision_summary + 3 aggregate
    # plots (spearman_boxplot, precision_heatmap, meff_scatter) in the same
    # rank-0 block. Plot functions are CSV-driven so they depend on
    # the two preceding writers.
    # Empty ranks short-circuit above and never reach
    # here; only ranks with at least one family in their slice arrive at
    # this barrier+gather region. Aggregate reads from disk (per-family
    # files written by analyze_family), so it does not depend on the
    # gathered summary payloads — only on rank-0-ness for write-once
    # semantics. plot_* functions import
    # matplotlib function-locally, so this rank-0 block is the first place
    # in the pipeline that meaningfully pulls matplotlib into sys.modules.
    if is_root():
        from nucleicbert.coevolution.aggregate import (
            build_aggregate_summary,
            build_precision_summary,
            build_novel_subset_summary,
        )
        from nucleicbert.coevolution.aggregate_plots import (
            plot_spearman_boxplot,
            plot_precision_heatmap,
            plot_meff_scatter,
        )
        csv_path = build_aggregate_summary(output_dir)
        _log(f"[aggregate] wrote {csv_path}", args.verbose)
        precision_csv_path = build_precision_summary(output_dir)
        _log(f"[aggregate] wrote {precision_csv_path}", args.verbose)
        # Only when --mars-index was passed.
        # SIBLING-NOT-NESTED indent:
        # nesting inside `if get_size() > 1:` would silently break
        # single-rank tier runs (the most common workflow).
        if args.mars_index is not None:
            novel_csv_path = build_novel_subset_summary(
                output_dir, threshold=args.novel_threshold,
            )
            _log(f"[aggregate] wrote {novel_csv_path}", args.verbose)
        # Plot functions return list[Path]; [0] is the PNG (or companion
        # CSV for precision_heatmap short-circuit). Log by file stem
        # to keep output concise.
        for paths in (
            plot_spearman_boxplot(output_dir),
            plot_precision_heatmap(output_dir),
            plot_meff_scatter(output_dir),
        ):
            _log(f"[aggregate] wrote {paths[0].name}", args.verbose)


def main() -> None:
    args = _parse_args()
    entries = _resolve_entries(args)
    # One-shot stderr disclaimer at tier entry when
    # --shuffle-columns is present. Text is EXACT (pytest capsys compares
    # substring). Not repeated per family — emitted once in main() before
    # any phase runs. Written directly to sys.stderr (instead of
    # warnings.warn) so the message bypasses the warnings module's
    # __warningregistry__ deduplication and always appears in stderr
    # exactly once per invocation.
    if args.shuffle_columns:
        sys.stderr.write(
            "Tier mode forwards --shuffle-columns to per-family analyses; "
            "tier-level dual-pass null control is deferred.\n"
        )
    if args.dry_run:
        _run_dry_run(entries, args)
        return
    if not args.skip_download:
        _run_download_phase(entries, args)
    if not args.download_only:
        _run_analysis_phase(entries, args)


if __name__ == "__main__":
    main()
