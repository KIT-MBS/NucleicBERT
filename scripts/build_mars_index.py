"""Build the MARS k-mer Jaccard index.

One-shot CLI invoked once per MARS corpus version. The output mars_index.npz
file is consumed by scripts/run_pipeline.py and scripts/run_msa_visualization.py
via the --mars-index PATH flag.

Usage::

    python scripts/build_mars_index.py \\
        --mars-corpus /path/to/mars_corpus_dir \\
        --output mars_index.npz \\
        [--k 15] \\
        [--max-sequences N] \\
        [--verbose]

CLI flags:
    --mars-corpus DIR     REQUIRED — directory containing *.txt shards
                          (one RNA sequence per line).
    --output PATH         REQUIRED — destination path for mars_index.npz;
                          parent directory created if missing.
    --k INT               k-mer length (default 15).
    --max-sequences N     Optional cap on sequences read (None = full corpus).
                          Use for CI / dev iteration on the real ~22M-seq MARS
                          corpus to avoid the 12-18 GB build memory requirement.
    --verbose / -v        Emit progress logs to stderr.

Timing target: under a minute on a 5-seq tmp corpus; under a minute on
the real 22M-seq MARS corpus (requires adequate RAM; see the build memory
note in nucleicbert.coevolution.mars_index).

Torch-isolation contract: no top-level imports from nucleicbert.coevolution.
The nucleicbert.coevolution.mars_index import is kept function-local inside
main() so ``python scripts/build_mars_index.py --help`` is fast and
torch-free (same pattern as scripts/run_pipeline.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the MARS k-mer Jaccard inverted index for the "
            "training-similarity analysis."
        )
    )
    parser.add_argument(
        "--mars-corpus",
        dest="mars_corpus",
        type=Path,
        required=True,
        help=(
            "Path to MARS corpus directory containing *.txt files "
            "(one RNA sequence per line)."
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        dest="output",
        type=Path,
        required=True,
        help="Output path for mars_index.npz (parent directory created if missing).",
    )
    parser.add_argument(
        "--k",
        dest="k",
        type=int,
        default=15,
        help="k-mer length (default 15).",
    )
    parser.add_argument(
        "--max-sequences",
        dest="max_sequences",
        type=int,
        default=None,
        help=(
            "Optional cap on number of sequences read (None = full corpus). "
            "For CI / dev iteration on the real 22M-seq MARS corpus."
        ),
    )
    parser.add_argument(
        "--verbose",
        "-v",
        dest="verbose",
        action="store_true",
        help="Emit progress logs to stderr.",
    )
    return parser.parse_args(argv)


def _log(msg: str, verbose: bool) -> None:
    """Write a progress message to stderr when --verbose is set."""
    if verbose:
        sys.stderr.write(f"[build_mars_index] {msg}\n")
        sys.stderr.flush()


def main(argv: list[str] | None = None) -> None:
    """Entry point for the build_mars_index CLI.

    Args:
        argv: Argument list (defaults to sys.argv[1:] when None).
    """
    args = _parse_args(argv)

    # --- Input validation (fail loudly) ---
    if not args.mars_corpus.is_dir():
        print(
            f"[build_mars_index] ERROR: --mars-corpus {args.mars_corpus!r} "
            f"is not an existing directory.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if args.k < 1:
        print(
            f"[build_mars_index] ERROR: --k must be >= 1, got {args.k}.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if args.max_sequences is not None and args.max_sequences < 1:
        print(
            f"[build_mars_index] ERROR: --max-sequences must be >= 1, "
            f"got {args.max_sequences}.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    # --- Build ---
    # Function-local import to keep module import torch-free.
    from nucleicbert.coevolution.mars_index import build_index, save

    _log(
        f"Building index from {args.mars_corpus} "
        f"(k={args.k}, max_sequences={args.max_sequences})...",
        args.verbose,
    )

    index = build_index(
        args.mars_corpus,
        k=args.k,
        max_sequences=args.max_sequences,
    )

    n_seqs = int(index["_meta"]["n_seqs"])
    n_kmers = int(index["kmer_keys"].size)
    n_postings = int(index["postings_seqids"].size)

    _log(
        f"Built: n_seqs={n_seqs}, n_unique_kmers={n_kmers}, "
        f"n_total_postings={n_postings}",
        args.verbose,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_path = save(index, args.output)

    _log(f"Wrote {out_path}", args.verbose)


if __name__ == "__main__":
    main()
