#!/usr/bin/env python
"""scripts/precompute_baselines.py — CPU-only baseline cache warmer.

Populates the content-addressed baselines cache (MI + pseudo-DCA) for every
family in a tier without touching torch or a GPU. Intended to be submitted to
a CPU-only partition ahead of GPU MLM runs so that the weight-independent
baseline stage does not occupy GPU time.

Requires the filtered FASTA for each family to already exist on disk — run
`scripts/run_pipeline.py --tier <T> --download-only` first.

Single-rank, single node:
    export OMP_NUM_THREADS=48
    python scripts/precompute_baselines.py \\
        --tier small \\
        --output-dir     runs/msas/small \\
        --baseline-cache runs/cache \\
        --verbose

Multi-rank, multi-node (round-robin family dispatch via MPI):
    export OMP_NUM_THREADS=12
    srun -N 2 -n 8 --cpus-per-task 12 \\
        python scripts/precompute_baselines.py \\
            --tier medium \\
            --output-dir     runs/msas/medium \\
            --baseline-cache runs/cache \\
            --verbose

Cache layout matches `scripts/run_pipeline.py`:
    {baseline_cache}/{accession}/baselines.npz

A later GPU run with the same `--baseline-cache DIR` hits the cache silently.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nucleicbert.coevolution.download import load_tier_manifest
from nucleicbert.coevolution.msa_baselines import MSABaselines
from nucleicbert.coevolution._mpi import (
    barrier,
    check_mpi_consistency,
    get_rank,
    get_size,
    is_root,
    scatter_families,
    warn_if_oversubscribed,
)


def _log(msg: str, verbose: bool) -> None:
    if verbose:
        print(msg, file=sys.stderr, flush=True)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute MSA baselines (MI + pseudo-DCA) into the shared cache.",
    )
    parser.add_argument("--tier", choices=["small", "medium", "large", "low_meff"], required=True)
    parser.add_argument("--accession", default=None,
                        help="Restrict to one family inside the tier.")
    parser.add_argument("--output-dir", dest="output_dir", type=Path, required=True,
                        help="Directory holding {accession}/alignment.filtered.fasta.")
    parser.add_argument("--baseline-cache", dest="baseline_cache", type=Path, required=True,
                        help="Parent directory for the per-family baselines.npz cache.")
    parser.add_argument("--force-recompute", dest="force_recompute", action="store_true",
                        help="Delete existing cache entries before recomputing.")
    parser.add_argument("--pseudocount", type=float, default=0.5)
    parser.add_argument("--gap-strategy", dest="gap_strategy",
                        choices=["fifth_state", "ignore"], default="fifth_state")
    parser.add_argument("--reweight-threshold", dest="reweight_threshold",
                        type=float, default=0.8)
    parser.add_argument("--gap-filter-threshold", dest="gap_filter_threshold",
                        type=float, default=0.5)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _resolve_entries(args: argparse.Namespace) -> list[dict]:
    tier_entries = load_tier_manifest(args.tier)
    if args.accession is None:
        return tier_entries
    matching = [e for e in tier_entries if e["accession"] == args.accession]
    if not matching:
        known = [e["accession"] for e in tier_entries]
        raise ValueError(
            f"--accession {args.accession!r} not in --tier {args.tier!r} manifest; "
            f"known accessions: {known}"
        )
    return matching


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    check_mpi_consistency()
    if is_root():
        warn_if_oversubscribed()

    entries = _resolve_entries(args)
    my_entries = scatter_families(entries)

    rank, size = get_rank(), get_size()
    _log(f"[rank {rank}/{size}] {len(my_entries)} families to process", args.verbose)

    for entry in my_entries:
        accession = entry["accession"]
        msa_path = args.output_dir / accession / "alignment.filtered.fasta"
        cache_path = args.baseline_cache / accession / "baselines.npz"

        if not msa_path.is_file():
            raise FileNotFoundError(
                f"[{accession}] filtered FASTA not found at {msa_path} — "
                f"run `run_pipeline.py --tier {args.tier} --download-only` first"
            )

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if args.force_recompute and cache_path.exists():
            _log(f"[rank {rank}] {accession}: removing existing cache {cache_path}",
                 args.verbose)
            cache_path.unlink()

        _log(f"[rank {rank}] {accession}: {msa_path} -> {cache_path}", args.verbose)
        MSABaselines(
            msa_path,
            pseudocount=args.pseudocount,
            gap_strategy=args.gap_strategy,
            reweight_threshold=args.reweight_threshold,
            gap_filter_threshold=args.gap_filter_threshold,
            baselines_cache=cache_path,
        )

    barrier()
    _log(f"[rank {rank}/{size}] done", args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
