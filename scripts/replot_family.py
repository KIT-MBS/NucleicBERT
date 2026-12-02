"""Re-render per-family coevolution plots from cached arrays.

Walks every pretrained run directory under ``--runs-root`` (same scope as
``aggregate_cross_family_metrics.py``: ``small`` / ``medium`` / ``large`` /
``low_meff`` runs that already produced ``pr_roc.csv``) and re-invokes the
visualization functions for every family. The model is NEVER
loaded -- inputs are recovered from the on-disk caches:

  * ``<family>/<method>.csv``                       → averaged_apc dict
  * ``<runs_root>/cache[-meff*]/<family>/baselines.npz`` → MI / DCA matrices
  * ``<family>/spearman_r.csv``, ``topk_overlap.csv`` → per_seq_metrics dict
  * ``<family>/apc_ablation_<m>.csv``               → averaged (pre-APC) +
                                                       averaged_dist_apc
  * ``<family>/attention_couplings.npz``            → attention_apc dict
  * ``<family>/training_similarity.csv``            → MARS distances
  * ``<family>/contacts.tsv`` (or symlink fallback) → known contact pairs

Plots whose inputs are unavailable for a given family are skipped with a
``[skip]`` log line. By default any plot whose ``.png`` is older than its
companion ``.csv`` is re-rendered, which is also what happens when CSVs are
present and PNG is absent. ``--force`` re-renders everything.

Per-family work is parallelised across ``--workers`` processes (default
min(8, cpu_count)).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Reuse the aggregator's run-discovery + cache-aware loaders verbatim so
# tier_of / cache-meff / symlink-fallback semantics stay in one place.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_cross_family_metrics import (  # noqa: E402
    _baseline_cache_dir,
    load_contacts,
    load_method_matrix,
    select_run_dirs,
    tier_of,
)

from nucleicbert.coevolution.apc import apply_apc, apply_distance_apc  # noqa: E402
from nucleicbert.coevolution.comparison import resolve_top_k  # noqa: E402
from nucleicbert.coevolution.visualization import (  # noqa: E402
    plot_distributions,
    plot_heatmaps,
    plot_summary,
)
from nucleicbert.coevolution.visualization_extras import (  # noqa: E402
    plot_accuracy_vs_similarity,
    plot_apc_ablation,
    plot_attention_per_layer,
    plot_calibration,
    plot_method_correlation,
    plot_paired_scatter,
    plot_pr_roc,
    plot_precision_stratified,
    plot_triptych,
)


MLM_METHODS = ("logprob", "mutation", "jsd", "ensemble")


# ---------------------------------------------------------------------------
# Per-family loaders
# ---------------------------------------------------------------------------

def _load_averaged_apc(family_dir: Path) -> dict[str, np.ndarray]:
    """Read averaged-APC matrices from the per-method heatmap CSVs."""
    out: dict[str, np.ndarray] = {}
    for method in MLM_METHODS:
        csv_path = family_dir / f"{method}.csv"
        if csv_path.exists():
            out[method] = pd.read_csv(csv_path, index_col=0).to_numpy(dtype=np.float64)
    return out


def _load_per_seq_metrics(family_dir: Path) -> dict | None:
    """Reload per_seq_metrics dict from spearman_r.csv + topk_overlap.csv."""
    out: dict[str, dict[str, dict[str, list[float]]]] = {}
    for metric in ("spearman_r", "topk_overlap"):
        csv_path = family_dir / f"{metric}.csv"
        if not csv_path.exists():
            return None
        df = pd.read_csv(csv_path)
        method_dict: dict[str, dict[str, list[float]]] = {}
        for method, mdf in df.groupby("method", sort=False):
            baselines: dict[str, list[float]] = {}
            for baseline, bdf in mdf.groupby("baseline", sort=False):
                vals = bdf.sort_values("sequence_idx")["value"].to_numpy(dtype=np.float64)
                baselines[str(baseline)] = vals.tolist()
            method_dict[str(method)] = baselines
        out[metric] = method_dict
    return out


def _build_summary_stats(per_seq_metrics: dict) -> dict:
    """Mirror analyze_family's summary_stats construction (mean+std per method/baseline/metric)."""
    stats: dict = {}
    methods = list(per_seq_metrics["spearman_r"].keys())
    for method in methods:
        stats[method] = {}
        for baseline in ("mi", "dca"):
            stats[method][baseline] = {}
            for metric in ("spearman_r", "topk_overlap"):
                vals = per_seq_metrics[metric][method][baseline]
                stats[method][baseline][metric] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
    return stats


def _load_apc_ablation_matrices(
    family_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Reconstruct (averaged, averaged_dist_apc) pairs from apc_ablation_*.csv.

    Returns (averaged, averaged_dist_apc); each dict only contains methods
    whose apc_ablation CSV exists. ``averaged_dist_apc[method]`` is omitted
    if the older 5-column schema (no ``dist_apc`` column) is encountered.
    """
    averaged: dict[str, np.ndarray] = {}
    dist_apc: dict[str, np.ndarray] = {}
    for csv_path in sorted(family_dir.glob("apc_ablation_*.csv")):
        method = csv_path.stem[len("apc_ablation_"):]
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        L = int(df[["i", "j"]].to_numpy().max()) + 1
        pre = np.full((L, L), np.nan, dtype=np.float64)
        pre[df["i"].to_numpy(dtype=np.int64), df["j"].to_numpy(dtype=np.int64)] = (
            df["pre_apc"].to_numpy(dtype=np.float64)
        )
        averaged[method] = pre
        if "dist_apc" in df.columns:
            d = np.full((L, L), np.nan, dtype=np.float64)
            d[df["i"].to_numpy(dtype=np.int64), df["j"].to_numpy(dtype=np.int64)] = (
                df["dist_apc"].to_numpy(dtype=np.float64)
            )
            dist_apc[method] = d
    return averaged, dist_apc


def _derive_pre_apc_from_per_seq(
    family_dir: Path,
) -> dict[str, np.ndarray]:
    """Fallback: average per-sequence stacks in per_seq_couplings.npz."""
    npz_path = family_dir / "per_seq_couplings.npz"
    if not npz_path.exists():
        return {}
    out: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as d:
        meta = json.loads(str(d["_meta"])) if "_meta" in d.files else {}
        methods = meta.get("methods", [k for k in d.files if k != "_meta"])
        for method in methods:
            if method not in d.files:
                continue
            stack = np.asarray(d[method], dtype=np.float64)  # [N, L, L]
            with np.errstate(invalid="ignore"):
                out[method] = np.nanmean(stack, axis=0)
    return out


def _load_attention(
    family_dir: Path,
) -> tuple[dict[tuple[int, int], np.ndarray], int | None, int | None] | None:
    """Load attention_couplings.npz into the dict shape plot_attention_per_layer wants."""
    npz_path = family_dir / "attention_couplings.npz"
    if not npz_path.exists():
        return None
    attention: dict[tuple[int, int], np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as d:
        meta = json.loads(str(d["_meta"])) if "_meta" in d.files else {}
        n_used = meta.get("n_samples_used")
        n_req = meta.get("sample_size_requested")
        for key in d.files:
            if key == "_meta":
                continue
            # Schema: "layer_<l>_head_<h>" (pipeline.py:_save attention writer).
            parts = key.split("_")
            if len(parts) >= 4 and parts[0] == "layer" and parts[2] == "head":
                attention[(int(parts[1]), int(parts[3]))] = np.asarray(
                    d[key], dtype=np.float64
                )
    if not attention:
        return None
    return attention, n_used, n_req


def _load_mars_distances(family_dir: Path) -> np.ndarray | None:
    csv_path = family_dir / "training_similarity.csv"
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path).sort_values("sequence_idx")
    return df["distance_to_nearest_mars_seq"].to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# Per-family driver
# ---------------------------------------------------------------------------

def _replot_one_family(family_dir: Path, runs_root: Path, tier: str,
                       min_sep: int = 6) -> dict:
    """Re-render every plot we have inputs for. Returns a status dict.

    ``min_sep`` MUST match what the pipeline ran with — the production CLI
    in scripts/run_pipeline.py defaults --min-sep to 6, and the hit/miss
    overlay drops contacts with ``|i-j| < min_sep`` from the picture
    entirely. Passing min_sep=1 here will render extra green dots that
    were hidden in the original plots and shrink top-K, so green-dot
    counts disagree with summary.png's precision@K.
    """
    family = family_dir.name
    status: dict = {"family": family, "run": family_dir.parent.name,
                    "rendered": [], "skipped": [], "errors": []}

    averaged_apc = _load_averaged_apc(family_dir)
    if not averaged_apc:
        status["skipped"].append("(no <method>.csv files; family has no MLM matrices)")
        return status

    mi_matrix = load_method_matrix(family_dir, "mi", runs_root)
    dca_matrix = load_method_matrix(family_dir, "dca", runs_root)
    contacts = load_contacts(family_dir, tier, runs_root)
    per_seq_metrics = _load_per_seq_metrics(family_dir)

    L = next(iter(averaged_apc.values())).shape[0]
    n_upper_min_sep = int(np.triu_indices(L, k=int(min_sep))[0].size)
    resolved_top_k = resolve_top_k(n_upper_min_sep, None, default_length=L)

    # --- plot_heatmaps -----------------------------------------------------
    try:
        plot_heatmaps(
            averaged_apc, str(family_dir),
            contacts=contacts, top_k=None, min_sep=min_sep,
        )
        status["rendered"].append("heatmaps")
    except Exception as exc:
        status["errors"].append(f"heatmaps: {exc!r}")

    # --- plot_distributions ------------------------------------------------
    if per_seq_metrics is not None:
        try:
            plot_distributions(per_seq_metrics, str(family_dir))
            status["rendered"].append("distributions")
        except Exception as exc:
            status["errors"].append(f"distributions: {exc!r}")
    else:
        status["skipped"].append("distributions (no spearman_r.csv/topk_overlap.csv)")

    # --- plot_summary ------------------------------------------------------
    if per_seq_metrics is not None:
        try:
            summary_stats = _build_summary_stats(per_seq_metrics)
            plot_summary(
                summary_stats,
                str(family_dir),
                contacts=contacts,
                matrices=averaged_apc if contacts is not None else None,
                k=None,
                min_sep=min_sep,
            )
            status["rendered"].append("summary")
        except Exception as exc:
            status["errors"].append(f"summary: {exc!r}")
    else:
        status["skipped"].append("summary (no per-seq metric CSVs)")

    # --- plot_triptych -----------------------------------------------------
    if mi_matrix is not None and dca_matrix is not None:
        try:
            plot_triptych(
                averaged_apc, mi_matrix, dca_matrix, str(family_dir),
                contacts=contacts, top_k=resolved_top_k, min_sep=min_sep,
            )
            status["rendered"].append("triptych")
        except Exception as exc:
            status["errors"].append(f"triptych: {exc!r}")
    else:
        status["skipped"].append("triptych (no MI/DCA cache)")

    # --- plot_apc_ablation -------------------------------------------------
    averaged_pre, averaged_dist_apc = _load_apc_ablation_matrices(family_dir)
    if not averaged_pre:
        averaged_pre = _derive_pre_apc_from_per_seq(family_dir)
        if averaged_pre and not averaged_dist_apc:
            averaged_dist_apc = {
                m: apply_distance_apc(mat).astype(np.float64)
                for m, mat in averaged_pre.items()
            }
    common = sorted(set(averaged_pre) & set(averaged_apc))
    if common:
        try:
            sub_pre = {m: averaged_pre[m] for m in common}
            sub_post = {m: averaged_apc[m] for m in common}
            sub_dist = (
                {m: averaged_dist_apc[m] for m in common
                 if m in averaged_dist_apc} or None
            )
            plot_apc_ablation(
                sub_pre, sub_post, str(family_dir),
                methods=common, contacts=contacts, top_k=resolved_top_k,
                averaged_dist_apc=sub_dist, min_sep=min_sep,
            )
            status["rendered"].append(f"apc_ablation({','.join(common)})")
        except Exception as exc:
            status["errors"].append(f"apc_ablation: {exc!r}")
    else:
        status["skipped"].append(
            "apc_ablation (no pre-APC matrices in apc_ablation_*.csv or per_seq_couplings.npz)"
        )

    # --- plot_method_correlation ------------------------------------------
    try:
        plot_method_correlation(averaged_apc, str(family_dir))
        status["rendered"].append("method_correlation")
    except Exception as exc:
        status["errors"].append(f"method_correlation: {exc!r}")

    # --- plot_paired_scatter ----------------------------------------------
    if per_seq_metrics is not None:
        try:
            plot_paired_scatter(per_seq_metrics, str(family_dir))
            status["rendered"].append("paired_scatter")
        except Exception as exc:
            status["errors"].append(f"paired_scatter: {exc!r}")
    else:
        status["skipped"].append("paired_scatter (no per-seq metrics)")

    # --- contacts-gated trio ----------------------------------------------
    if contacts is not None and mi_matrix is not None and dca_matrix is not None:
        try:
            plot_pr_roc(
                averaged_apc, mi_matrix, dca_matrix, contacts, str(family_dir),
            )
            status["rendered"].append("pr_roc")
        except Exception as exc:
            status["errors"].append(f"pr_roc: {exc!r}")
        try:
            plot_precision_stratified(
                averaged_apc, mi_matrix, dca_matrix, contacts, str(family_dir),
            )
            status["rendered"].append("precision_stratified")
        except Exception as exc:
            status["errors"].append(f"precision_stratified: {exc!r}")
        try:
            plot_calibration(
                averaged_apc, mi_matrix, dca_matrix, contacts, str(family_dir),
                n_bins=10,
            )
            status["rendered"].append("calibration")
        except Exception as exc:
            status["errors"].append(f"calibration: {exc!r}")
    else:
        missing = []
        if contacts is None:
            missing.append("contacts")
        if mi_matrix is None:
            missing.append("mi")
        if dca_matrix is None:
            missing.append("dca")
        status["skipped"].append(
            f"pr_roc/precision_stratified/calibration (missing: {','.join(missing)})"
        )

    # --- plot_attention_per_layer -----------------------------------------
    attn = _load_attention(family_dir)
    if attn is not None and mi_matrix is not None and dca_matrix is not None:
        attention_apc, n_used, n_req = attn
        try:
            plot_attention_per_layer(
                attention_apc, mi_matrix, dca_matrix, str(family_dir),
                sample_size_requested=n_req,
                n_samples_used=n_used,
                npz_file="attention_couplings.npz",
            )
            status["rendered"].append("attention_per_layer")
        except Exception as exc:
            status["errors"].append(f"attention_per_layer: {exc!r}")
    elif attn is None:
        status["skipped"].append("attention_per_layer (no attention_couplings.npz)")
    else:
        status["skipped"].append("attention_per_layer (no MI/DCA cache)")

    # --- plot_accuracy_vs_similarity --------------------------------------
    mars = _load_mars_distances(family_dir)
    if mars is not None and per_seq_metrics is not None:
        try:
            plot_accuracy_vs_similarity(
                per_seq_metrics, mars, str(family_dir),
            )
            status["rendered"].append("accuracy_vs_similarity")
        except Exception as exc:
            status["errors"].append(f"accuracy_vs_similarity: {exc!r}")
    elif mars is None:
        status["skipped"].append("accuracy_vs_similarity (no training_similarity.csv)")
    else:
        status["skipped"].append("accuracy_vs_similarity (no per-seq metrics)")

    return status


def _replot_one_family_safe(args: tuple[Path, Path, str, int]) -> dict:
    family_dir, runs_root, tier, min_sep = args
    try:
        return _replot_one_family(family_dir, runs_root, tier, min_sep=min_sep)
    except Exception as exc:  # pragma: no cover — defensive: report instead of dying
        return {
            "family": family_dir.name,
            "run": family_dir.parent.name,
            "rendered": [],
            "skipped": [],
            "errors": [f"FATAL: {exc!r}\n{traceback.format_exc()}"],
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root", type=Path, required=True,
        help="Directory holding the run directories, msas/ and cache/ "
             "(same as aggregate_cross_family_metrics.py --runs-root).",
    )
    parser.add_argument(
        "--workers", type=int,
        default=min(8, os.cpu_count() or 1),
        help="Process-pool size (default: min(8, cpu_count)).",
    )
    parser.add_argument(
        "--family", action="append", default=None,
        help="Restrict to specific RFAM accessions (repeatable). Default: all.",
    )
    parser.add_argument(
        "--run-glob", default=None,
        help="Restrict to run dirs whose name matches this glob (e.g. 'large-meff*').",
    )
    parser.add_argument(
        "--min-sep", type=int, default=6,
        help="Minimum |i-j| for hit/miss overlay + top-K candidate pool. "
             "MUST match what scripts/run_pipeline.py was invoked with "
             "(default 6 mirrors that CLI's default).",
    )
    args = parser.parse_args()

    runs_by_scope = select_run_dirs(args.runs_root)
    runs: list[Path] = []
    for scope_runs in runs_by_scope.values():
        runs.extend(scope_runs)
    if args.run_glob is not None:
        import fnmatch
        runs = [r for r in runs if fnmatch.fnmatch(r.name, args.run_glob)]
    if not runs:
        print(f"No completed runs found under {args.runs_root}", file=sys.stderr)
        return 2

    # Build the work list: (family_dir, runs_root, tier, min_sep) tuples.
    work: list[tuple[Path, Path, str, int]] = []
    family_filter = set(args.family) if args.family else None
    for run in runs:
        tier = tier_of(run)
        for sub in sorted(run.iterdir()):
            if not sub.is_dir():
                continue
            if not (sub / "pr_roc.csv").exists() and not (sub / "summary.csv").exists():
                continue
            if family_filter is not None and sub.name not in family_filter:
                continue
            work.append((sub, args.runs_root, tier, args.min_sep))

    print(f"Re-plotting {len(work)} family-runs across {len(runs)} runs "
          f"using {args.workers} workers (min_sep={args.min_sep})...")

    if args.workers <= 1:
        results = [_replot_one_family_safe(item) for item in work]
    else:
        # spawn so matplotlib's Agg backend initialises cleanly per worker.
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futures = {ex.submit(_replot_one_family_safe, item): item for item in work}
            results = []
            for fut in as_completed(futures):
                res = fut.result()
                results.append(res)
                tag = f"[{res['run']}/{res['family']}]"
                if res["errors"]:
                    print(f"{tag} rendered={res['rendered']} "
                          f"skipped={res['skipped']} errors={res['errors']}")
                else:
                    print(f"{tag} rendered={res['rendered']} "
                          + (f"skipped={res['skipped']}" if res["skipped"] else ""))

    # Aggregate report.
    total_rendered = sum(len(r["rendered"]) for r in results)
    total_errors = sum(len(r["errors"]) for r in results)
    fams_with_errors = [r for r in results if r["errors"]]
    print(f"\nDone. {len(results)} families, {total_rendered} plot groups rendered, "
          f"{total_errors} errors across {len(fams_with_errors)} families.")
    if fams_with_errors:
        print("\nFamilies with errors:")
        for r in fams_with_errors:
            print(f"  [{r['run']}/{r['family']}]")
            for e in r["errors"]:
                print(f"    - {e.splitlines()[0]}")
    return 0 if total_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
