"""Cross-family aggregation of contact-prediction metrics.

For every completed family under ``pretrained-*`` runs (skipping ``finetuned-*``
and any family whose run failed before producing ``pr_roc.csv``), compute
TopL / Top2L / AUPRC / Enrichment-Factor for each method against three
different reference (positive) sets:

  * ``true_contacts`` — the canonical Rfam known-contact set (default).
  * ``dca_topL``      — the top-L upper-triangle pairs of the DCA matrix.
  * ``mi_topL``       — the top-L upper-triangle pairs of the MI matrix.

For each reference R the script writes a self-contained tree:

  <out>/<R>/per_family_metrics.csv
  <out>/<R>/metric_vs_meff_<metric>.pdf   (4 metrics)
  <out>/<R>/metric_vs_mars_<metric>.pdf   (4 metrics)
  <out>/<R>/violin_<metric>.pdf           (4 metrics)
  <out>/<R>/summary_grid.pdf              (4 x 3 overview)
  <out>/<R>/<mlm_method>/...              one subdir per MLM method, filtered
                                          to {mlm_method, mi, dca, random}

Method matrices come from the per-family CSVs ``<family>/<method>.csv`` for
MLM methods and from ``cache/<family>/baselines.npz`` for MI / DCA. The
``random`` method has no matrix — its expected metric values are used.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nucleicbert.coevolution.aggregate import pretty_method

# Module-level flag, toggled in main() from --also-png. When True, every
# fig save writes a 150-dpi PNG alongside the canonical PDF (for slide
# decks / quick previews; the PDFs remain the primary artefact).
_ALSO_PNG: bool = False


def _save_fig(fig: plt.Figure, pdf_path: Path) -> None:
    """Save ``fig`` to ``pdf_path`` (vector) and, when ``--also-png`` is set,
    also to a sibling ``.png`` at 150 dpi. Centralised so future format
    flags add one line each instead of touching every savefig call site.
    """
    fig.savefig(pdf_path)
    if _ALSO_PNG:
        fig.savefig(pdf_path.with_suffix(".png"), dpi=150)


METRICS = ["TopL", "Top2L", "AUPRC", "EF"]
MLM_METHODS = ["logprob", "mutation", "jsd", "ensemble", "epistasis"]
BASELINE_METHODS = ["mi", "dca", "random"]
ALL_METHODS = MLM_METHODS + BASELINE_METHODS
VIOLIN_METHODS = ["random", "logprob", "mutation", "jsd", "ensemble", "epistasis", "mi", "dca"]

REFERENCES = ["true_contacts", "dca_topL", "mi_topL"]

# Forschungszentrum Jülich corporate-design palette:
#   Jülich blue 1     #023d6b   primary
#   Jülich blue 2     #adbde3   primary (light)
#   Light grey        #ebebeb   secondary
#   Lemon             #faeb5a   secondary
#   Raspberry         #eb5f73   secondary
#   Grass green       #b9d25f   secondary
#   Hyacinth violet   #af82b9   secondary
#   Apricot           #fab45a   secondary
METHOD_COLOR = {
    "logprob": "#023d6b",   # Jülich blue 1
    "mutation": "#eb5f73",  # Raspberry
    "jsd": "#af82b9",       # Hyacinth violet
    "ensemble": "#adbde3",  # Jülich blue 2
    "epistasis": "#faeb5a", # Lemon
    "mi": "#fab45a",        # Apricot
    "dca": "#b9d25f",       # Grass green
    "random": "#ebebeb",    # Light grey
}


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

# Scope: a top-level grouping of runs that gets its own aggregate output tree.
# "main" pools small/medium/large; "low_meff" stays separate so the M_eff plot
# can call out the very-low-M_eff regime without mixing the two populations.
SCOPES = ("main", "low_meff")
_MAIN_TIERS = ("small", "medium", "large")


# Top-level scratch dirs that aren't pipeline runs.
_NON_RUN_DIRS = frozenset({
    "_aggregate_cross_family", "cache", "logs", "msas", "old", "old1",
})


def select_run_dirs(runs_root: Path) -> dict[str, list[Path]]:
    """Discover all eligible runs grouped by scope, sorted oldest→newest.

    Returns ``{scope_name: [run_dirs]}``. Multiple runs per tier are kept
    so that artificial-M_eff sweeps (``<tier>-meff<N>-<timestamp>``) and
    the unconstrained reference run all contribute rows to the same scope
    — each (run, family) pair becomes its own row in
    ``per_family_metrics.csv``, and the M_eff scatter naturally fills the
    low-M_eff regime with multiple points per family.

    Eligible run dirs: any subdir whose name token-matches one of
    ``small``/``medium``/``large``/``low_meff`` per ``tier_of()`` AND
    contains at least one ``RFxxxxx/pr_roc.csv``.
    """
    by_tier: dict[str, list[Path]] = {
        "small": [], "medium": [], "large": [], "low_meff": [],
    }
    for run in runs_root.iterdir():
        if not run.is_dir() or run.name in _NON_RUN_DIRS:
            continue
        if run.name.startswith("finetuned-"):
            continue   # user said pretrained-only
        tier = tier_of(run)
        if tier not in by_tier:
            continue
        if not any((sub / "pr_roc.csv").exists() for sub in run.iterdir()
                   if sub.is_dir()):
            continue
        by_tier[tier].append(run)

    chosen: dict[str, list[Path]] = {scope: [] for scope in SCOPES}
    for tier in _MAIN_TIERS:
        chosen["main"].extend(sorted(by_tier[tier], key=lambda p: p.name))
    chosen["low_meff"].extend(sorted(by_tier["low_meff"], key=lambda p: p.name))
    return chosen


def tier_of(run: Path) -> str:
    """Identify a run's tier from its directory name. Checks ``low_meff``
    first because a naive substring match would otherwise mis-classify it
    (e.g. ``small`` would match ``pretrained-small-...`` but ``low_meff``
    contains no shared token with the main tiers, so order-sensitivity is
    really about preferring the most-specific match).
    """
    n = run.name
    if "low_meff" in n:
        return "low_meff"
    if "small" in n:
        return "small"
    if "medium" in n:
        return "medium"
    if "large" in n:
        return "large"
    return "unknown"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _resolve_msas_symlink(path: Path, runs_root: Path) -> Path | None:
    """Translate a broken cluster-scratch-anchored symlink to the local mount.

    The pipeline writes per-family ``metadata.json`` and ``contacts.tsv`` as
    symlinks pointing into the cluster's ``<scratch>/.../msas/<x>/<family>/``.
    On the local read-only mount those targets aren't reachable, but the same
    files live under ``<runs_root>/msas/<x>/<family>/`` because the local
    mount mirrors the cluster's scratch tree from ``runs_root`` downward.
    Returns the local Path if it exists, else ``None``.
    """
    if not path.is_symlink():
        return None
    target = os.readlink(path)
    idx = target.rfind("/msas/")
    if idx < 0:
        return None
    local = runs_root / target[idx + 1:]    # +1 strips the leading "/"
    return local if local.exists() else None


def load_metadata(family_dir: Path, tier: str, runs_root: Path) -> dict:
    """Load metadata.json with a three-step lookup that handles M_eff sweeps:

    1. Direct read if the per-family file is reachable.
    2. Otherwise translate the symlink target through the local mount —
       this is the path that hits ``msas/<tier>-meff<N>/<family>/`` for
       artificial-M_eff runs (and ``msas/<tier>/<family>/`` for unconstrained
       runs that also store the file as a symlink).
    3. Last-ditch fallback to ``<runs_root>/msas/<tier>/<family>/`` for runs
       whose metadata.json was written as a real file rather than a symlink.
    """
    meta_path = family_dir / "metadata.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    resolved = _resolve_msas_symlink(meta_path, runs_root)
    if resolved is not None:
        return json.loads(resolved.read_text())
    fallback = runs_root / "msas" / tier / family_dir.name / "metadata.json"
    return json.loads(fallback.read_text())


def load_contacts(family_dir: Path, tier: str, runs_root: Path) -> np.ndarray | None:
    """Return [N,2] int array of contact pairs (0-indexed). Same lookup
    strategy as ``load_metadata``: direct → symlink-target translation →
    legacy ``msas/<tier>/<family>/`` fallback.
    """
    primary = family_dir / "contacts.tsv"
    if primary.exists():
        return pd.read_csv(primary, sep="\t", header=None).to_numpy(dtype=np.int64)
    resolved = _resolve_msas_symlink(primary, runs_root)
    if resolved is not None:
        return pd.read_csv(resolved, sep="\t", header=None).to_numpy(dtype=np.int64)
    fallback = runs_root / "msas" / tier / family_dir.name / "contacts.tsv"
    if fallback.exists():
        return pd.read_csv(fallback, sep="\t", header=None).to_numpy(dtype=np.int64)
    return None


def _baseline_cache_dir(run_name: str, runs_root: Path) -> Path:
    """Pick the right MI/DCA cache subdir for a run.

    The pipeline keys the cache by filtered-FASTA SHA256, so an unconstrained
    run and an M_eff-capped run for the same family produce different cache
    entries that must NOT share a directory (overwriting trips the loader's
    header-mismatch guard). Submission convention: M_eff sweeps pass
    ``BASELINE_CACHE=<runs_root>/cache-meff<N>``; unconstrained runs use the
    default ``<runs_root>/cache``.
    """
    cap = parse_meff_cap(run_name)
    return runs_root / (f"cache-meff{cap}" if cap is not None else "cache")


def load_method_matrix(
    family_dir: Path, method: str, runs_root: Path,
) -> np.ndarray | None:
    """Load L×L coupling matrix for a method, or None if unavailable."""
    if method in ("logprob", "mutation", "jsd", "ensemble", "epistasis"):
        path = family_dir / f"{method}.csv"
        if not path.exists():
            return None
        return pd.read_csv(path, index_col=0).to_numpy(dtype=np.float64)
    if method in ("mi", "dca"):
        cache_root = _baseline_cache_dir(family_dir.parent.name, runs_root)
        cache = cache_root / family_dir.name / "baselines.npz"
        if not cache.exists():
            return None
        with np.load(cache) as d:
            key = f"{method}_matrix"
            if key not in d:
                return None
            return np.asarray(d[key], dtype=np.float64)
    if method == "random":
        return None
    raise ValueError(f"unknown method: {method}")


def load_per_seq_couplings(
    family_dir: Path,
) -> tuple[dict[str, np.ndarray], dict] | None:
    """Load per-sequence MLM coupling stacks from ``per_seq_couplings.npz``.

    The file is written by ``analyze_family(..., save_per_seq_matrices=True)``
    in pipeline.py:_save_per_seq_couplings. Each method-keyed array has shape
    ``[N, L, L]`` (float32, NaN at gap rows/cols). Returns ``None`` if the
    family was scored without ``--save-per-seq-matrices``.

    The ``ensemble`` array (when present) is post-APC mean-rank per the meta
    header's ``per_method_apc_state``; the other MLM arrays are pre-APC raw
    scatter-back outputs. APC normalisation is irrelevant for top-K
    extraction (it doesn't change ranks) so we treat them uniformly here.
    """
    npz_path = family_dir / "per_seq_couplings.npz"
    if not npz_path.exists():
        return None
    with np.load(npz_path, allow_pickle=False) as d:
        meta = json.loads(str(d["_meta"]))
        arrays: dict[str, np.ndarray] = {}
        for method in meta["methods"]:
            arrays[method] = np.asarray(d[method], dtype=np.float64)
    return arrays, meta


# ---------------------------------------------------------------------------
# Reference / metric machinery
# ---------------------------------------------------------------------------

def upper_tri_pairs(L: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(L, k=1)


def topk_pair_set(matrix: np.ndarray, k: int) -> set[tuple[int, int]]:
    """Return canonical (i<j) tuples for the top-k upper-triangle pairs."""
    L = matrix.shape[0]
    iu, ju = upper_tri_pairs(L)
    vals = matrix[iu, ju]
    vals = np.where(np.isnan(vals), -np.inf, vals)
    order = np.argsort(-vals, kind="stable")
    return {(int(iu[idx]), int(ju[idx])) for idx in order[:k]}


def contacts_to_set(contacts: np.ndarray) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for a, b in contacts:
        a, b = int(a), int(b)
        if a == b:
            continue
        if a > b:
            a, b = b, a
        out.add((a, b))
    return out


def compute_metrics_against_ref(
    matrix: np.ndarray | None, ref_set: set[tuple[int, int]], L: int,
) -> dict[str, float] | None:
    """Compute TopL / Top2L / AUPRC / EF for ``matrix`` using ``ref_set`` as
    the positive set. Returns None if ``matrix`` is None.
    """
    if matrix is None:
        return None
    n_pairs = L * (L - 1) // 2
    iu, ju = upper_tri_pairs(L)
    vals = matrix[iu, ju]
    vals = np.where(np.isnan(vals), -np.inf, vals)
    order = np.argsort(-vals, kind="stable")
    iu_sorted = iu[order]
    ju_sorted = ju[order]
    labels = np.fromiter(
        ((int(i), int(j)) in ref_set for i, j in zip(iu_sorted, ju_sorted)),
        count=len(order), dtype=bool,
    )
    P_total = int(labels.sum())
    base_rate = P_total / n_pairs if n_pairs > 0 else float("nan")
    if P_total == 0:
        return {
            "TopL": float("nan"), "Top2L": float("nan"),
            "AUPRC": float("nan"), "EF": float("nan"),
        }
    tp = np.cumsum(labels.astype(np.int64))
    # Prepend (precision=1, recall=0) origin to match standard PR convention.
    tp_full = np.concatenate([[0], tp])
    fp_full = np.concatenate([[0], np.cumsum((~labels).astype(np.int64))])
    denom = tp_full + fp_full
    precision = np.where(denom > 0, tp_full / np.maximum(denom, 1), 1.0)
    recall = tp_full / max(P_total, 1)
    auprc = float(np.trapezoid(precision, recall))

    def prec_at(k: int) -> float:
        return float(precision[k]) if 0 < k <= n_pairs else float("nan")

    topL = prec_at(L)
    top2L = prec_at(2 * L)
    ef = topL / base_rate if base_rate > 0 and not np.isnan(topL) else float("nan")
    return {"TopL": topL, "Top2L": top2L, "AUPRC": auprc, "EF": ef}


def random_metrics(L: int, ref_set: set[tuple[int, int]], family: str) -> dict[str, float]:
    """Empirical random baseline: generate one symmetric L×L Gaussian matrix
    seeded deterministically by the family name, then score it against the
    reference set with the same machinery as the real coupling matrices.

    The user-facing definition: "random creates a random coupling matrix
    and uses this for the contact prediction." Variance across families in
    the violin plots now reflects both the per-family base rate AND the
    per-family random draw — closer to a useful "what would a random
    predictor look like on this dataset" reference than the prior closed-form
    expectation (which was a constant per base-rate).
    """
    seed = zlib.crc32(family.encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.RandomState(seed)
    M = rng.standard_normal((L, L)).astype(np.float64)
    M = (M + M.T) * 0.5
    metrics = compute_metrics_against_ref(M, ref_set, L)
    if metrics is None:
        return {"TopL": float("nan"), "Top2L": float("nan"),
                "AUPRC": float("nan"), "EF": float("nan")}
    return metrics


# ---------------------------------------------------------------------------
# Per-family driver
# ---------------------------------------------------------------------------

def _build_reference_sets(
    family_dir: Path, tier: str, runs_root: Path,
    matrices: dict[str, np.ndarray | None], L: int,
) -> dict[str, set[tuple[int, int]] | None]:
    """Build the three reference (positive) sets shared across per-family
    and per-sequence metric pipelines. Returns one entry per ``REFERENCES``
    key; entries can be ``None`` when the underlying source is missing
    (no ``contacts.tsv`` for true_contacts, no MI/DCA cache for the
    classical-method top-L sets).
    """
    contacts = load_contacts(family_dir, tier, runs_root)
    return {
        "true_contacts": (
            contacts_to_set(contacts) if contacts is not None else None
        ),
        "dca_topL": (
            topk_pair_set(matrices["dca"], L)
            if matrices.get("dca") is not None else None
        ),
        "mi_topL": (
            topk_pair_set(matrices["mi"], L)
            if matrices.get("mi") is not None else None
        ),
    }


_MEFF_CAP_RE = re.compile(r"-meff(\d+)-")


def parse_meff_cap(run_name: str) -> int | None:
    """Extract the artificial M_eff cap from a run name like
    ``small-meff5-20260507-...``. Returns the integer cap, or ``None`` for
    unconstrained runs (no ``-meffN-`` token in the name)."""
    m = _MEFF_CAP_RE.search(run_name)
    return int(m.group(1)) if m else None


def collect_family_all_refs(
    family_dir: Path, tier: str, runs_root: Path,
) -> dict[str, list[dict]]:
    """Build per-method rows for one family, for every reference set.

    Returns ``{reference_name: [row_dicts]}``. A reference whose required
    matrix is missing yields an empty list under that key.
    """
    pr_path = family_dir / "pr_roc.csv"
    if not pr_path.exists():
        return {ref: [] for ref in REFERENCES}

    meta = load_metadata(family_dir, tier, runs_root)
    L = int(meta["msa_length"])
    m_eff = float(meta["m_eff"])
    n_seqs = int(meta.get("n_seqs_filtered", 0))

    sim_path = family_dir / "training_similarity.csv"
    if sim_path.exists():
        sim = pd.read_csv(sim_path)
        mars_mean = float(sim.distance_to_nearest_mars_seq.mean())
        mars_median = float(sim.distance_to_nearest_mars_seq.median())
    else:
        mars_mean = float("nan")
        mars_median = float("nan")

    # Load every method's matrix once (some may be None).
    matrices: dict[str, np.ndarray | None] = {
        m: load_method_matrix(family_dir, m, runs_root) for m in ALL_METHODS
    }
    # Sanity: any non-None matrix must be L×L.
    for name, mat in matrices.items():
        if mat is not None and mat.shape != (L, L):
            raise ValueError(
                f"{family_dir.name}/{name} matrix shape {mat.shape} != ({L},{L})"
            )

    # Build reference sets.
    n_pairs = L * (L - 1) // 2
    ref_sets = _build_reference_sets(family_dir, tier, runs_root, matrices, L)

    out: dict[str, list[dict]] = {ref: [] for ref in REFERENCES}
    for ref_name, ref_set in ref_sets.items():
        if ref_set is None:
            continue
        base_rate = len(ref_set) / n_pairs if n_pairs > 0 else float("nan")
        for method in ALL_METHODS:
            mat = matrices[method]
            if method == "random":
                metrics = random_metrics(L, ref_set, family_dir.name)
            else:
                metrics = compute_metrics_against_ref(mat, ref_set, L)
                if metrics is None:
                    continue  # method matrix unavailable for this family
            out[ref_name].append({
                "family": family_dir.name,
                "tier": tier,
                "run_name": family_dir.parent.name,
                "meff_cap": parse_meff_cap(family_dir.parent.name),
                "sequence_length_L": L,
                "m_eff": m_eff,
                "mars_distance_mean": mars_mean,
                "mars_distance_median": mars_median,
                "n_seqs_filtered": n_seqs,
                "reference": ref_name,
                "n_positives": len(ref_set),
                "base_rate": base_rate,
                "method": method,
                **metrics,
            })
    return out


def collect_family_per_seq_all_refs(
    family_dir: Path, tier: str, runs_root: Path,
) -> dict[str, list[dict]]:
    """Per-sequence equivalent of ``collect_family_all_refs``.

    Reads ``per_seq_couplings.npz`` (one ``[N, L, L]`` stack per MLM method,
    pre-APC raw or post-APC mean-rank for ensemble) and ``training_similarity.csv``
    (per-sequence MARS Jaccard distance) and computes TopL / Top2L / AUPRC / EF
    for each (sequence, MLM method) pair against the family-level reference
    sets (true_contacts, dca_topL, mi_topL).

    Returns ``{reference: [row_dicts]}`` with one row per (sequence, method).
    Returns empty lists when ``per_seq_couplings.npz`` is missing — i.e. the
    family was scored without ``--save-per-seq-matrices``.

    MI / DCA / random / per-seq are out of scope here: MI and DCA are
    family-aggregated by construction (no per-seq matrices saved), and the
    per-seq plots are intended to show MLM-method spread across the MSA.
    """
    empty = {ref: [] for ref in REFERENCES}
    coupling_bundle = load_per_seq_couplings(family_dir)
    if coupling_bundle is None:
        return empty
    per_seq_arrays, _ps_meta = coupling_bundle

    sim_path = family_dir / "training_similarity.csv"
    if not sim_path.exists():
        return empty
    sim_df = pd.read_csv(sim_path)
    mars_lookup = dict(zip(
        sim_df.sequence_idx.astype(int),
        sim_df.distance_to_nearest_mars_seq.astype(float),
    ))

    meta = load_metadata(family_dir, tier, runs_root)
    L = int(meta["msa_length"])
    n_pairs = L * (L - 1) // 2
    m_eff = float(meta["m_eff"])

    # Family-level reference matrices (MI/DCA from cache, contacts from TSV)
    # — needed to build the same three reference sets the per-family pipeline
    # uses. Loaded individually rather than pulling all_methods to keep this
    # function independent of the BERT method matrix CSVs.
    family_matrices: dict[str, np.ndarray | None] = {
        "mi": load_method_matrix(family_dir, "mi", runs_root),
        "dca": load_method_matrix(family_dir, "dca", runs_root),
    }
    ref_sets = _build_reference_sets(family_dir, tier, runs_root,
                                     family_matrices, L)

    # Sanity: per-seq stacks must agree on (N, L, L); shape mismatch is a
    # pipeline bug we want to surface loudly (fail loudly).
    n_seqs_ps = next(iter(per_seq_arrays.values())).shape[0]
    for method, stack in per_seq_arrays.items():
        if stack.shape != (n_seqs_ps, L, L):
            raise ValueError(
                f"{family_dir.name}/per_seq_couplings.npz[{method}] shape "
                f"{stack.shape} != ({n_seqs_ps},{L},{L})"
            )

    out: dict[str, list[dict]] = {ref: [] for ref in REFERENCES}
    for ref_name, ref_set in ref_sets.items():
        if ref_set is None:
            continue
        base_rate = len(ref_set) / n_pairs if n_pairs > 0 else float("nan")
        for method, stack in per_seq_arrays.items():
            for seq_idx in range(n_seqs_ps):
                metrics = compute_metrics_against_ref(stack[seq_idx], ref_set, L)
                if metrics is None:
                    continue
                out[ref_name].append({
                    "family": family_dir.name,
                    "tier": tier,
                    "run_name": family_dir.parent.name,
                    "meff_cap": parse_meff_cap(family_dir.parent.name),
                    "sequence_idx": seq_idx,
                    "sequence_length_L": L,
                    "m_eff": m_eff,
                    "mars_distance": mars_lookup.get(seq_idx, float("nan")),
                    "reference": ref_name,
                    "n_positives": len(ref_set),
                    "base_rate": base_rate,
                    "method": method,
                    **metrics,
                })
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _scatter(
    ax: plt.Axes, df: pd.DataFrame, x_col: str, y_col: str,
    methods: list[str], log_x: bool = False, x_label: str = "",
):
    for method in methods:
        sub = df[df.method == method]
        if sub.empty:
            continue
        ax.scatter(
            sub[x_col], sub[y_col],
            s=42, alpha=0.85, label=pretty_method(method),
            color=METHOD_COLOR.get(method, "k"),
            edgecolor="white", linewidth=0.6,
        )
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x_label or x_col)
    ax.set_ylabel(y_col)
    ax.grid(True, alpha=0.3)


def _scatter_overlay(
    ax: plt.Axes, df: pd.DataFrame, x_col: str, y_col: str,
    methods: list[str], marker: str = "x", legend_suffix: str = "",
) -> None:
    """Add a second scatter pass to an existing axis with a distinct marker
    style. Used to overlay M_eff-capped points on top of the unconstrained
    cohort without disturbing axis labels/scale set by the prior _scatter call.

    ``marker="x"`` / ``"+"`` are *unfilled* glyphs in matplotlib — their
    visible strokes come from the edge, so we set ``edgecolor=color`` (and a
    visible ``linewidth``) instead of leaving it blank like the filled
    primary scatter does.
    """
    for method in methods:
        sub = df[df.method == method]
        if sub.empty:
            continue
        color = METHOD_COLOR.get(method, "k")
        ax.scatter(
            sub[x_col], sub[y_col],
            s=55, alpha=0.85, marker=marker,
            label=f"{pretty_method(method)}{legend_suffix}",
            color=color, edgecolor=color, linewidth=1.4,
        )


def _violin(ax: plt.Axes, df: pd.DataFrame, y_col: str, methods: list[str]):
    data, keep = [], []
    for m in methods:
        vals = df[df.method == m][y_col].dropna().to_numpy()
        if len(vals) >= 1:
            data.append(vals)
            keep.append(m)
    if not data:
        return
    positions = np.arange(len(keep))
    parts = ax.violinplot(
        data, positions=positions, showmeans=False,
        showmedians=True, widths=0.8,
    )
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(METHOD_COLOR.get(keep[i], "k"))
        body.set_edgecolor("black")
        body.set_alpha(0.55)
    for k in ("cmedians", "cbars", "cmins", "cmaxes"):
        if k in parts:
            parts[k].set_color("black")
            parts[k].set_linewidth(1.0)
    rng = np.random.RandomState(0)
    for i, vals in enumerate(data):
        jitter = (rng.rand(len(vals)) - 0.5) * 0.18
        ax.scatter(
            np.full_like(vals, positions[i], dtype=float) + jitter,
            vals, s=22, color="black", alpha=0.75, zorder=3,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([pretty_method(m) for m in keep], rotation=30, ha="right")
    ax.set_ylabel(y_col)
    ax.grid(True, axis="y", alpha=0.3)


def _per_seq_mars_scatter(
    ax: plt.Axes, df_ps: pd.DataFrame, df_family: pd.DataFrame,
    y_col: str, methods: list[str],
) -> tuple[list, list]:
    """Scatter per-sequence points (small, semi-transparent) over the
    training-corpus distance, with per-family aggregates overlaid in
    distinct markers per method:
      * MLM methods → filled circle, black ring
      * MI          → ``+``
      * DCA         → ``x``

    The unfilled glyphs ``+`` and ``x`` get their visible strokes from
    ``edgecolor=color`` (matplotlib draws nothing if you set
    ``edgecolor="none"`` on these — same gotcha as in ``_scatter_overlay``).

    Returns ``(legend_handles, legend_labels)`` ordered as: all family
    entries first (most salient), then all per-seq entries.
    """
    family_marker_overrides = {"mi": "+", "dca": "x"}
    fam_handles: list = []
    fam_labels: list[str] = []
    ps_handles: list = []
    ps_labels: list[str] = []
    for method in methods:
        color = METHOD_COLOR.get(method, "k")
        # Per-seq drawn FIRST so the family glyphs sit on top visually.
        sub_ps = df_ps[df_ps.method == method] if df_ps is not None else None
        if sub_ps is not None and not sub_ps.empty:
            h = ax.scatter(
                sub_ps["mars_distance"], sub_ps[y_col],
                s=10, alpha=0.35, color=color, edgecolor="none",
            )
            ps_handles.append(h)
            ps_labels.append(f"{pretty_method(method)} (per-seq)")
        sub_fam = df_family[df_family.method == method]
        if not sub_fam.empty:
            marker = family_marker_overrides.get(method, "o")
            if marker == "o":
                h = ax.scatter(
                    sub_fam["mars_distance_mean"], sub_fam[y_col],
                    s=32, marker=marker, color=color,
                    edgecolor="black", linewidth=1.0,
                )
            else:
                # ``+`` / ``x`` are unfilled; the visible strokes are the
                # marker edges. Bigger size + thicker line so they read at
                # the same visual weight as the filled circles.
                h = ax.scatter(
                    sub_fam["mars_distance_mean"], sub_fam[y_col],
                    s=64, marker=marker, color=color,
                    edgecolor=color, linewidth=2.0,
                )
            fam_handles.append(h)
            fam_labels.append(f"{pretty_method(method)} (family)")
    ax.set_xlabel("Jaccard distance to nearest training sequence")
    ax.set_ylabel(y_col)
    ax.grid(True, alpha=0.3)
    return fam_handles + ps_handles, fam_labels + ps_labels


def _draw_method_triplet(
    ax: plt.Axes,
    data_per_method: list[np.ndarray],
    methods: list[str],
    positions: list[float],
    rng: np.random.RandomState,
) -> None:
    """Draw three method-coloured violins (with overlaid points) at the given
    x positions. Methods with no data are silently skipped — caller decides
    whether the surrounding figure is still worth writing.
    """
    plotted_pos: list[float] = []
    plotted_data: list[np.ndarray] = []
    plotted_methods: list[str] = []
    for p, d, m in zip(positions, data_per_method, methods):
        if len(d) > 0:
            plotted_pos.append(p)
            plotted_data.append(d)
            plotted_methods.append(m)
    if not plotted_data:
        return
    parts = ax.violinplot(
        plotted_data, positions=plotted_pos,
        showmeans=False, showmedians=True, widths=0.8,
    )
    for body, m in zip(parts["bodies"], plotted_methods):
        body.set_facecolor(METHOD_COLOR.get(m, "k"))
        body.set_edgecolor("black")
        body.set_alpha(0.55)
    for k in ("cmedians", "cbars", "cmins", "cmaxes"):
        if k in parts:
            parts[k].set_color("black")
            parts[k].set_linewidth(1.0)
    for p, d in zip(plotted_pos, plotted_data):
        jitter = (rng.rand(len(d)) - 0.5) * 0.18
        ax.scatter(
            np.full_like(d, p, dtype=float) + jitter, d,
            s=18, color="black", alpha=0.75, zorder=3,
        )


def _cohort_data(
    df: pd.DataFrame, metric: str, methods: list[str],
) -> list[np.ndarray]:
    return [df[df.method == m][metric].dropna().to_numpy() for m in methods]


def _quartet_methods(focal_mlm: str) -> list[str]:
    """Method ordering for the cohort violins: ``random`` on the left as a
    null-prediction reference, then the focal MLM, then the two classical
    coevolution baselines.
    """
    return ["random", focal_mlm, "mi", "dca"]


def _quartet_title(focal_mlm: str, suffix: str) -> str:
    return (
        f"random, {pretty_method(focal_mlm)}, MI, DCA "
        f"— {suffix}"
    )


def _render_full_vs_cap_pair(
    df: pd.DataFrame, metric: str, focal_mlm: str, cap: int, out_dir: Path,
) -> None:
    """Two side-by-side quartets sharing the y-axis:
       left  = random | focal MLM | MI | DCA on full-MSA rows;
       right = same four methods on rows with ``meff_cap == cap``.

    Output: ``violin_<metric>_full_vs_meff<cap>.pdf``. Skipped when either
    cohort has no data.
    """
    methods = _quartet_methods(focal_mlm)
    df_full = df[df.meff_cap.isna()]
    df_low = df[df.meff_cap == cap]
    if df_full.empty or df_low.empty:
        return
    full_data = _cohort_data(df_full, metric, methods)
    low_data = _cohort_data(df_low, metric, methods)
    if all(len(d) == 0 for d in full_data) or all(len(d) == 0 for d in low_data):
        return

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    rng = np.random.RandomState(0)
    positions_full = [0.0, 1.0, 2.0, 3.0]
    positions_low = [5.0, 6.0, 7.0, 8.0]
    _draw_method_triplet(ax, full_data, methods, positions_full, rng)
    _draw_method_triplet(ax, low_data, methods, positions_low, rng)

    ax.axvline(4.0, color="#888", linestyle=":", linewidth=1.0)
    ax.set_xticks(positions_full + positions_low)
    ax.set_xticklabels(
        [pretty_method(m) for m in methods] * 2,
        rotation=30, ha="right",
    )
    ax.set_ylabel(metric)
    ax.set_title(
        f"{metric}: " + _quartet_title(focal_mlm, f"full MSA vs M_eff ≤ {cap}")
    )
    ax.grid(True, axis="y", alpha=0.3)

    for x_center, label in [(1.5, "full MSA"), (6.5, f"M_eff ≤ {cap}")]:
        ax.annotate(
            label, xy=(x_center, -0.20),
            xycoords=("data", "axes fraction"),
            ha="center", va="top", fontsize=10, fontweight="bold",
        )
    fig.subplots_adjust(bottom=0.24)
    _save_fig(fig, out_dir / f"violin_{metric}_full_vs_meff{cap}.pdf")
    plt.close(fig)


def _render_full_vs_all_cohorts(
    df: pd.DataFrame, metric: str, focal_mlm: str, out_dir: Path,
) -> None:
    """All cohorts side by side: full | M_eff≤20 | M_eff≤10 | M_eff≤5, in
    descending-cap order. Four method-coloured violins per cohort
    (``random``, focal MLM, MI, DCA), one cohort = one quartet, with
    vertical dividers between cohorts.

    Output: ``violin_<metric>_full_vs_lowmeff.pdf``. Skipped when either the
    full-MSA cohort or every M_eff cohort is empty.
    """
    methods = _quartet_methods(focal_mlm)
    df_full = df[df.meff_cap.isna()]
    caps_desc = sorted(
        df.meff_cap.dropna().astype(int).unique().tolist(), reverse=True,
    )
    if df_full.empty or not caps_desc:
        return

    cohorts: list[tuple[str, pd.DataFrame]] = [("full MSA", df_full)]
    cohorts.extend((f"M_eff ≤ {c}", df[df.meff_cap == c]) for c in caps_desc)

    base_step = 5.0
    n_cohorts = len(cohorts)
    fig_w = max(9.0, 3.5 * n_cohorts + 1.0)
    fig, ax = plt.subplots(figsize=(fig_w, 5.0))
    rng = np.random.RandomState(0)

    all_xticks: list[float] = []
    for idx, (label, df_cohort) in enumerate(cohorts):
        positions = [idx * base_step + off for off in (0.0, 1.0, 2.0, 3.0)]
        all_xticks.extend(positions)
        data = _cohort_data(df_cohort, metric, methods)
        _draw_method_triplet(ax, data, methods, positions, rng)
        if idx > 0:
            ax.axvline(idx * base_step - 1.0, color="#888",
                       linestyle=":", linewidth=1.0)

    ax.set_xticks(all_xticks)
    ax.set_xticklabels(
        [pretty_method(m) for m in methods] * n_cohorts,
        rotation=30, ha="right",
    )
    ax.set_ylabel(metric)
    ax.set_title(f"{metric}: " + _quartet_title(focal_mlm, "by M_eff cohort"))
    ax.grid(True, axis="y", alpha=0.3)

    for idx, (label, _) in enumerate(cohorts):
        x_center = idx * base_step + 1.5
        ax.annotate(
            label, xy=(x_center, -0.20),
            xycoords=("data", "axes fraction"),
            ha="center", va="top", fontsize=10, fontweight="bold",
        )
    fig.subplots_adjust(bottom=0.24)
    _save_fig(fig, out_dir / f"violin_{metric}_full_vs_lowmeff.pdf")
    plt.close(fig)


def _render_full_vs_meff_capped_pooled(
    df: pd.DataFrame, metric: str, focal_mlm: str, out_dir: Path,
) -> None:
    """Two-quartet plot pooling every M_eff sweep into a single right-hand
    cohort labelled "M_eff capped". Output:
    ``violin_<metric>_full_vs_meff_capped.pdf``. Skipped when no capped
    rows exist for this scope.
    """
    methods = _quartet_methods(focal_mlm)
    df_full = df[df.meff_cap.isna()]
    df_low = df[df.meff_cap.notna()]
    if df_full.empty or df_low.empty:
        return
    full_data = _cohort_data(df_full, metric, methods)
    low_data = _cohort_data(df_low, metric, methods)
    if all(len(d) == 0 for d in full_data) or all(len(d) == 0 for d in low_data):
        return

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    rng = np.random.RandomState(0)
    positions_full = [0.0, 1.0, 2.0, 3.0]
    positions_low = [5.0, 6.0, 7.0, 8.0]
    _draw_method_triplet(ax, full_data, methods, positions_full, rng)
    _draw_method_triplet(ax, low_data, methods, positions_low, rng)

    ax.axvline(4.0, color="#888", linestyle=":", linewidth=1.0)
    ax.set_xticks(positions_full + positions_low)
    ax.set_xticklabels(
        [pretty_method(m) for m in methods] * 2,
        rotation=30, ha="right",
    )
    ax.set_ylabel(metric)
    ax.set_title(
        f"{metric}: " + _quartet_title(focal_mlm, "full MSA vs M_eff capped")
    )
    ax.grid(True, axis="y", alpha=0.3)

    for x_center, label in [(1.5, "full MSA"), (6.5, "M_eff capped")]:
        ax.annotate(
            label, xy=(x_center, -0.20),
            xycoords=("data", "axes fraction"),
            ha="center", va="top", fontsize=10, fontweight="bold",
        )
    fig.subplots_adjust(bottom=0.24)
    _save_fig(fig, out_dir / f"violin_{metric}_full_vs_meff_capped.pdf")
    plt.close(fig)


def _render_full_vs_low_meff_tier(
    df_main: pd.DataFrame, df_low_tier: pd.DataFrame,
    metric: str, focal_mlm: str, out_dir: Path,
) -> None:
    """Two-quartet plot comparing the *main* scope's full-MSA rows against
    the dedicated low-M_eff tier's rows (different family set, naturally
    sparse seed alignments). Output:
    ``violin_<metric>_full_vs_low_meff_tier.pdf``.

    Filters main to ``meff_cap.isna()`` so the artificial M_eff sweeps
    don't dilute the "full MSA" cohort. Skipped if either side is empty.
    """
    methods = _quartet_methods(focal_mlm)
    df_main_full = df_main[df_main.meff_cap.isna()]
    if df_main_full.empty or df_low_tier.empty:
        return
    main_data = _cohort_data(df_main_full, metric, methods)
    low_data = _cohort_data(df_low_tier, metric, methods)
    if all(len(d) == 0 for d in main_data) or all(len(d) == 0 for d in low_data):
        return

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    rng = np.random.RandomState(0)
    positions_main = [0.0, 1.0, 2.0, 3.0]
    positions_low = [5.0, 6.0, 7.0, 8.0]
    _draw_method_triplet(ax, main_data, methods, positions_main, rng)
    _draw_method_triplet(ax, low_data, methods, positions_low, rng)

    ax.axvline(4.0, color="#888", linestyle=":", linewidth=1.0)
    ax.set_xticks(positions_main + positions_low)
    ax.set_xticklabels(
        [pretty_method(m) for m in methods] * 2,
        rotation=30, ha="right",
    )
    ax.set_ylabel(metric)
    ax.set_title(
        f"{metric}: " + _quartet_title(
            focal_mlm, "main full MSA vs low-M_eff tier",
        )
    )
    ax.grid(True, axis="y", alpha=0.3)
    for x_center, label in [(1.5, "main full MSA"), (6.5, "low-M_eff tier")]:
        ax.annotate(
            label, xy=(x_center, -0.20),
            xycoords=("data", "axes fraction"),
            ha="center", va="top", fontsize=10, fontweight="bold",
        )
    fig.subplots_adjust(bottom=0.24)
    _save_fig(fig, out_dir / f"violin_{metric}_full_vs_low_meff_tier.pdf")
    plt.close(fig)


def _render_meff_cohort_violins(
    df: pd.DataFrame, metric: str, focal_mlm: str, out_dir: Path,
) -> None:
    """Per-MLM-subdir dispatcher emitting all four M_eff-comparison violins:
       * ``violin_<metric>_full_vs_lowmeff.pdf``       — all cohorts side by side
       * ``violin_<metric>_full_vs_meff_capped.pdf``   — every cap pooled into one
       * ``violin_<metric>_full_vs_meff<N>.pdf``       — one paired plot per cap

    No-op if there is no full-MSA cohort or no capped runs at all.
    """
    if df.empty:
        return
    caps_desc = sorted(
        df.meff_cap.dropna().astype(int).unique().tolist(), reverse=True,
    )
    if not caps_desc:
        return
    _render_full_vs_all_cohorts(df, metric, focal_mlm, out_dir)
    _render_full_vs_meff_capped_pooled(df, metric, focal_mlm, out_dir)
    for cap in caps_desc:
        _render_full_vs_cap_pair(df, metric, focal_mlm, cap, out_dir)


def render_individual_plots(
    df: pd.DataFrame, out_dir: Path, ref_name: str,
    df_per_seq: pd.DataFrame | None = None,
    focal_mlm: str | None = None,
    df_low_meff_tier: pd.DataFrame | None = None,
) -> None:
    """Render the per-(scope, reference) plot set into ``out_dir``.

    Default plots (M_eff scatter, L scatter, training-corpus scatter for
    TopL/Top2L/AUPRC, regular per-method violin, per-seq scatter) use
    ONLY the unconstrained-MSA cohort (``meff_cap`` NaN) so that artificial-
    M_eff sweep rows don't inflate the distributions. The exception is the
    EF-vs-training-corpus scatter, which keeps the M_eff-capped points
    visible as a separate ``x``-marker series.

    ``focal_mlm`` (when set, e.g. while writing a per-MLM subdir like
    ``ensemble/``) gates the additional cohort-violin plots — those only
    make sense in the per-MLM context where they can show the focal MLM
    method against MI/DCA split by full-MSA vs M_eff sweeps.

    ``df_low_meff_tier`` (when set together with ``focal_mlm``) triggers
    the cross-scope ``violin_<metric>_full_vs_low_meff_tier.pdf`` per
    metric — full-MSA cohort from this scope vs the dedicated low-M_eff
    tier (a separate family set with naturally sparse seed alignments).
    """
    df_full = df[df.meff_cap.isna()]
    df_capped = df[df.meff_cap.notna()]
    df_per_seq_full = (
        df_per_seq[df_per_seq.meff_cap.isna()]
        if df_per_seq is not None else None
    )

    scatter_methods = [m for m in ALL_METHODS if m in df_full.method.unique()]
    violin_methods = [m for m in VIOLIN_METHODS if m in df_full.method.unique()]

    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        _scatter(ax, df_full, "m_eff", metric, scatter_methods,
                 log_x=True, x_label="M_eff (log scale)")
        ax.set_title(f"{metric} vs M_eff")
        ax.legend(loc="best", fontsize=8, frameon=True)
        fig.tight_layout()
        _save_fig(fig, out_dir / f"metric_vs_meff_{metric}.pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        _scatter(ax, df_full, "sequence_length_L", metric, scatter_methods,
                 log_x=False, x_label="Sequence length L")
        ax.set_title(f"{metric} vs L")
        ax.legend(loc="best", fontsize=8, frameon=True)
        fig.tight_layout()
        _save_fig(fig, out_dir / f"metric_vs_L_{metric}.pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        _scatter(ax, df_full, "mars_distance_mean", metric, scatter_methods,
                 log_x=False,
                 x_label="Mean Jaccard distance to nearest training sequence")
        # EF vs training-corpus distance keeps the M_eff-capped points
        # visible as a distinct ``x``-marker overlay (per request — useful
        # because EF normalises by base-rate so cohorts are comparable).
        if metric == "EF" and not df_capped.empty:
            _scatter_overlay(
                ax, df_capped, "mars_distance_mean", metric, scatter_methods,
                marker="x", legend_suffix=" (M_eff capped)",
            )
        ax.set_title(f"{metric} vs distance to training corpus")
        ax.legend(loc="best", fontsize=8, frameon=True)
        fig.tight_layout()
        _save_fig(fig, out_dir / f"metric_vs_mars_{metric}.pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        _violin(ax, df_full, metric, violin_methods)
        ax.set_title(f"{metric} per method")
        fig.tight_layout()
        _save_fig(fig, out_dir / f"violin_{metric}.pdf")
        plt.close(fig)

        # Per-sequence training-corpus-distance scatter with family-level
        # overlay (only written when per-seq data exists for this scope).
        if df_per_seq_full is not None and not df_per_seq_full.empty:
            ps_methods = [m for m in scatter_methods
                          if m in df_per_seq_full.method.unique()
                          or m in df_full.method.unique()]
            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            handles, labels = _per_seq_mars_scatter(
                ax, df_per_seq_full, df_full, metric, ps_methods,
            )
            ax.set_title(f"{metric} per sequence vs distance to training corpus")
            ax.legend(handles, labels, loc="best", fontsize=7, frameon=True, ncol=2)
            fig.tight_layout()
            _save_fig(fig, out_dir / f"metric_vs_mars_{metric}_per_seq.pdf")
            plt.close(fig)

        # Full-MSA-vs-M_eff-cohort violin plots in the per-MLM subdir context.
        # Use the *unfiltered* df so that both cohorts are available to the
        # cohort renderers. Emits the all-cohorts overview, the pooled
        # full-vs-capped pair, and one paired plot per cap level.
        if focal_mlm is not None:
            _render_meff_cohort_violins(df, metric, focal_mlm, out_dir)
            # Cross-scope: this scope's full-MSA cohort vs dedicated
            # low-M_eff tier (different family set). Skipped automatically
            # when df_low_meff_tier is None or empty.
            if df_low_meff_tier is not None and not df_low_meff_tier.empty:
                _render_full_vs_low_meff_tier(
                    df, df_low_meff_tier, metric, focal_mlm, out_dir,
                )


def render_grid(df: pd.DataFrame, out_dir: Path, ref_name: str) -> None:
    df_full = df[df.meff_cap.isna()]
    df_capped = df[df.meff_cap.notna()]
    scatter_methods = [m for m in ALL_METHODS if m in df_full.method.unique()]
    violin_methods = [m for m in VIOLIN_METHODS if m in df_full.method.unique()]

    fig, axes = plt.subplots(
        nrows=len(METRICS), ncols=4, figsize=(20, 4 * len(METRICS)),
    )
    for r, metric in enumerate(METRICS):
        _scatter(axes[r, 0], df_full, "m_eff", metric, scatter_methods,
                 log_x=True, x_label="M_eff (log)")
        axes[r, 0].set_title(f"{metric} vs M_eff")
        _scatter(axes[r, 1], df_full, "sequence_length_L", metric, scatter_methods,
                 log_x=False, x_label="Sequence length L")
        axes[r, 1].set_title(f"{metric} vs L")
        _scatter(axes[r, 2], df_full, "mars_distance_mean", metric, scatter_methods,
                 log_x=False, x_label="Mean training-corpus distance")
        if metric == "EF" and not df_capped.empty:
            _scatter_overlay(
                axes[r, 2], df_capped, "mars_distance_mean", metric,
                scatter_methods, marker="x",
            )
        axes[r, 2].set_title(f"{metric} vs distance to training corpus")
        _violin(axes[r, 3], df_full, metric, violin_methods)
        axes[r, 3].set_title(f"{metric} per method")

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=METHOD_COLOR[m],
                   label=pretty_method(m),
                   markeredgecolor="white", markeredgewidth=0.6)
        for m in scatter_methods
    ]
    fig.legend(
        handles=handles, loc="upper center",
        ncol=len(scatter_methods), bbox_to_anchor=(0.5, 0.97),
        frameon=False, fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_fig(fig, out_dir / "summary_grid.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def write_reference_tree(
    df: pd.DataFrame, ref_name: str, out_dir: Path,
    df_per_seq: pd.DataFrame | None = None,
    df_low_meff_tier: pd.DataFrame | None = None,
) -> None:
    """Write CSV + plots for a single reference, including per-MLM subdirs.

    When ``df_per_seq`` is non-empty, also write a ``per_seq_metrics.csv`` and
    per-sequence MARS-distance scatter plots into the same directory tree.

    When ``df_low_meff_tier`` is non-empty, the per-MLM subdirs also receive
    ``violin_<metric>_full_vs_low_meff_tier.pdf`` — a quartet plot comparing
    this scope's full-MSA cohort to the dedicated low-M_eff tier. Threaded
    through ``render_individual_plots`` only when ``focal_mlm`` is set.
    """
    column_order = [
        "family", "tier", "run_name", "meff_cap",
        "sequence_length_L", "m_eff",
        "mars_distance_mean", "mars_distance_median",
        "n_seqs_filtered", "reference", "n_positives", "base_rate", "method",
        "TopL", "Top2L", "AUPRC", "EF",
    ]
    df = df[column_order]
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_family_metrics.csv", index=False, float_format="%.6f")
    render_individual_plots(df, out_dir, ref_name, df_per_seq=df_per_seq)
    render_grid(df, out_dir, ref_name)
    if df_per_seq is not None and not df_per_seq.empty:
        ps_cols = [
            "family", "tier", "run_name", "meff_cap",
            "sequence_idx", "sequence_length_L", "m_eff",
            "mars_distance", "reference", "n_positives", "base_rate", "method",
            "TopL", "Top2L", "AUPRC", "EF",
        ]
        df_per_seq[ps_cols].to_csv(
            out_dir / "per_seq_metrics.csv", index=False, float_format="%.6f",
        )
        ps_summary = (
            f"; per-seq: {len(df_per_seq)} rows, "
            f"{df_per_seq.family.nunique()} fams, "
            f"{df_per_seq.method.nunique()} methods"
        )
    else:
        ps_summary = ""
    print(f"  Wrote {out_dir} ({len(df)} rows, {df.family.nunique()} families{ps_summary})")

    baselines_in_df = [m for m in BASELINE_METHODS if m in df.method.unique()]
    for mlm in MLM_METHODS:
        if mlm not in df.method.unique():
            continue
        keep = [mlm] + baselines_in_df
        sub = df[df.method.isin(keep)].copy()
        sub_ps = (
            df_per_seq[df_per_seq.method == mlm].copy()
            if df_per_seq is not None and not df_per_seq.empty
            else None
        )
        sub_low_tier = (
            df_low_meff_tier[df_low_meff_tier.method.isin(keep)].copy()
            if df_low_meff_tier is not None and not df_low_meff_tier.empty
            else None
        )
        sub_dir = out_dir / mlm
        sub_dir.mkdir(parents=True, exist_ok=True)
        sub.to_csv(sub_dir / "per_family_metrics.csv",
                   index=False, float_format="%.6f")
        if sub_ps is not None and not sub_ps.empty:
            sub_ps[ps_cols].to_csv(
                sub_dir / "per_seq_metrics.csv",
                index=False, float_format="%.6f",
            )
        render_individual_plots(
            sub, sub_dir, ref_name, df_per_seq=sub_ps, focal_mlm=mlm,
            df_low_meff_tier=sub_low_tier,
        )
        render_grid(sub, sub_dir, ref_name)
        print(f"    {sub_dir} ({len(sub)} rows, methods={keep})")


def _try_load_cached_scope(
    scope_dir: Path, expected_run_names: set[str],
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]] | None:
    """Reuse the previous-run per-family + per-sequence CSVs as a data cache.

    The script already writes ``<scope_dir>/<reference>/per_family_metrics.csv``
    (and optionally ``per_seq_metrics.csv``) on every successful run, so those
    files double as the cache. Returns ``(rows_by_ref, ps_rows_by_ref)`` —
    both dicts of ``ref_name -> list[dict]`` — when every expected per-family
    CSV exists AND its ``run_name`` set matches the on-disk run set,
    ``None`` otherwise (treated as a cache miss → full recompute).

    Stale-cache invalidation: if the runs found at ``runs_root`` (passed in
    via ``expected_run_names``) differ from the ``run_name`` set serialised
    into the cached CSVs, drop the cache and recompute. This catches the
    common "submitted a new M_eff sweep, didn't pass --force-recompute" case.

    Per-seq CSVs are *optional* per-reference: a scope where no family was
    scored with ``--save-per-seq-matrices`` will have empty per-seq lists.
    """
    rows_by_ref: dict[str, list[dict]] = {}
    ps_rows_by_ref: dict[str, list[dict]] = {}
    for ref in REFERENCES:
        fam_csv = scope_dir / ref / "per_family_metrics.csv"
        if not fam_csv.exists():
            return None
        df = pd.read_csv(fam_csv)
        # Cache from before the run_name column existed → invalidate.
        if "run_name" not in df.columns:
            return None
        cached_runs = set(df.run_name.dropna().astype(str).unique())
        if cached_runs != expected_run_names:
            return None
        rows_by_ref[ref] = df.to_dict("records")
        ps_csv = scope_dir / ref / "per_seq_metrics.csv"
        ps_rows_by_ref[ref] = (
            pd.read_csv(ps_csv).to_dict("records") if ps_csv.exists() else []
        )
    return rows_by_ref, ps_rows_by_ref


def _collect_scope_data(
    runs: list[Path], runs_root: Path,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Walk each run / family, build per-family + per-sequence row dicts."""
    rows_by_ref: dict[str, list[dict]] = {ref: [] for ref in REFERENCES}
    ps_rows_by_ref: dict[str, list[dict]] = {ref: [] for ref in REFERENCES}
    for run in runs:
        tier = tier_of(run)
        for fam_dir in sorted(p for p in run.iterdir()
                              if p.is_dir() and p.name.startswith("RF")):
            fam_rows = collect_family_all_refs(fam_dir, tier, runs_root)
            total = sum(len(v) for v in fam_rows.values())
            if total == 0:
                print(f"  {fam_dir.name}: skipped (no pr_roc.csv)")
                continue
            for ref, rows in fam_rows.items():
                rows_by_ref[ref].extend(rows)
            # Optional per-sequence pass (only when the family was scored
            # with --save-per-seq-matrices). Returns empty lists otherwise.
            ps_rows = collect_family_per_seq_all_refs(fam_dir, tier, runs_root)
            ps_total = sum(len(v) for v in ps_rows.values())
            for ref, rows in ps_rows.items():
                ps_rows_by_ref[ref].extend(rows)
            head = next(iter(v for v in fam_rows.values() if v))[0]
            counts = ", ".join(
                f"{ref}={len(rows_by_ref[ref])}" for ref in REFERENCES
            )
            ps_tag = f", per_seq+={ps_total}" if ps_total else ""
            print(
                f"  {fam_dir.name}: L={head['sequence_length_L']}, "
                f"M_eff={head['m_eff']:.1f}; cumulative ({counts}){ps_tag}"
            )
    return rows_by_ref, ps_rows_by_ref


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root", type=Path, required=True,
        help="Directory holding the run directories (pretrained-<tier>-*), "
             "msas/ and cache/ (layout written by scripts/run_pipeline.sbatch).",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Output directory (default: <runs-root>/_aggregate_cross_family).",
    )
    parser.add_argument(
        "--force-recompute", action="store_true",
        help="Bypass the per-scope CSV cache (per_family_metrics.csv + "
             "per_seq_metrics.csv under <out>/[<scope>/]<reference>/) and "
             "rebuild everything from the raw runs. Default behaviour reuses "
             "the cached CSVs when present so plot-only iterations skip the "
             "expensive per-sequence metric pass.",
    )
    parser.add_argument(
        "--also-png", action="store_true",
        help="In addition to the canonical .pdf for every figure, also write "
             "a 150-dpi .png sibling. Useful for slide decks / quick "
             "previews; PDFs remain the primary artefact for paper figures.",
    )
    args = parser.parse_args()

    global _ALSO_PNG
    _ALSO_PNG = args.also_png

    runs_root: Path = args.runs_root
    out_dir: Path = args.out if args.out is not None else runs_root / "_aggregate_cross_family"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_by_scope = select_run_dirs(runs_root)
    if not any(runs_by_scope.values()):
        print(f"No completed pretrained-* runs found under {runs_root}", file=sys.stderr)
        return 2

    # Phase 1 — collect per-scope dataframes (cache-or-walk). Held in memory
    # so phase 2 can thread the low_meff tier into the main scope's render.
    scope_dfs: dict[str, dict[str, pd.DataFrame]] = {}
    scope_ps_dfs: dict[str, dict[str, pd.DataFrame | None]] = {}
    for scope, runs in runs_by_scope.items():
        if not runs:
            continue
        print(f"\n=== scope: {scope} ===")
        for r in runs:
            print(f"  [{tier_of(r)}] {r.name}")

        scope_dir = out_dir if scope == "main" else (out_dir / scope)

        expected_runs = {r.name for r in runs}
        cached = (
            None if args.force_recompute
            else _try_load_cached_scope(scope_dir, expected_runs)
        )
        if cached is not None:
            rows_by_ref, ps_rows_by_ref = cached
            cache_summary = ", ".join(
                f"{ref}={len(rows_by_ref[ref])}"
                + (f"+{len(ps_rows_by_ref[ref])}ps"
                   if ps_rows_by_ref[ref] else "")
                for ref in REFERENCES
            )
            print(f"  [cache] reusing {scope_dir}/<ref>/*_metrics.csv "
                  f"({cache_summary}); pass --force-recompute to rebuild")
        else:
            if args.force_recompute:
                print("  [cache] --force-recompute set; rebuilding from scratch")
            else:
                print(f"  [cache] miss — recomputing for {len(expected_runs)} run(s)")
            rows_by_ref, ps_rows_by_ref = _collect_scope_data(runs, runs_root)

        scope_dfs[scope] = {
            ref: pd.DataFrame(rows_by_ref[ref])
            for ref in REFERENCES if rows_by_ref[ref]
        }
        scope_ps_dfs[scope] = {
            ref: (pd.DataFrame(ps_rows_by_ref[ref])
                  if ps_rows_by_ref.get(ref) else None)
            for ref in REFERENCES
        }

    # Phase 2 — render. Each scope's tree gets written; the "main" scope
    # additionally receives ``df_low_meff_tier`` per ref so its per-MLM
    # subdirs can emit ``violin_<metric>_full_vs_low_meff_tier.pdf`` against
    # the dedicated low-M_eff tier (if present). The "main" scope keeps the
    # existing path layout (<out>/<reference>/...) so downstream consumers
    # don't break; "low_meff" goes under <out>/low_meff/<reference>/... .
    for scope, dfs_by_ref in scope_dfs.items():
        scope_dir = out_dir if scope == "main" else (out_dir / scope)
        low_tier_dfs = (
            scope_dfs.get("low_meff", {}) if scope == "main" else {}
        )
        for ref in REFERENCES:
            df = dfs_by_ref.get(ref)
            if df is None:
                print(f"\n[{scope}] reference {ref}: no rows produced — skipping")
                continue
            df_ps = scope_ps_dfs[scope].get(ref)
            df_low_tier = low_tier_dfs.get(ref)
            print(f"\n[{scope}] reference {ref}: "
                  f"{len(df)} rows, {df.family.nunique()} families"
                  + (f"; per-seq {len(df_ps)} rows" if df_ps is not None else "")
                  + (f"; low_meff-tier {len(df_low_tier)} rows"
                     if df_low_tier is not None else ""))
            write_reference_tree(
                df, ref, scope_dir / ref,
                df_per_seq=df_ps,
                df_low_meff_tier=df_low_tier,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
