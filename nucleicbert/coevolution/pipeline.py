"""pipeline — per-family MSA analysis helper extracted from run_msa_visualization.py.

Provides analyze_family(scorer, msa_path, output_dir, ...) — a single
library call that runs MI/DCA baselines, per-sequence MLM scoring,
averaging + APC, plots, and visualization_summary.json write.

Imports torch indirectly via CouplingScorer type hint only; all heavy
imports (MSABaselines, score_msa, visualization) are top-level since
the caller has already built a scorer (Stage 0 is upstream).

NOT wired into nucleicbert/coevolution/__init__.py — callers
use direct submodule imports to preserve login-node torch isolation for
run_pipeline.py's --download-only mode.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nucleicbert.coevolution import (
    MSABaselines,
    apply_apc,
    apply_distance_apc,
    spearman_r,
    topk_overlap,
    score_msa,
    average_matrices,
    plot_heatmaps,
    plot_distributions,
    plot_summary,
)
from nucleicbert.coevolution.comparison import (
    resolve_top_k,
    _average_rank,  # mean-rank ensemble uses tie-aware ranks
)
# Used by Stage 6.6 to derive n_samples_used (post-clamp)
# for the attention_couplings.npz _meta header. Imported at module top because
# fasta_utils is stdlib-only (no torch / matplotlib leak); canonical path
# matches existing call sites in msa_scoring.py / msa_baselines.py /
# prepare.py / visualization_extras.py.
from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta


# ---------------------------------------------------------------------------
# Structured return type for analyze_family when the
# caller opts into ``return_matrices=True``. The bare-dict return shape
# (``return_matrices=False`` default) is preserved for backward
# compatibility.
# ---------------------------------------------------------------------------


@dataclass
class AnalyzeFamilyMatrices:
    """Computed coupling matrices returned by analyze_family when
    ``return_matrices=True``.

    Public fields mirror the Stage-1/Stage-4 bindings in analyze_family:
      * ``averaged_apc`` -- POST-APC per-method dict
        ``{method: [L, L] np.ndarray}`` (Stage 4 output).
      * ``mi_matrix`` -- Stage-1 MI coupling matrix (APC'd inside
        ``MSABaselines.compute_mi``).
      * ``dca_matrix`` -- Stage-1 pseudo-DCA Frobenius-norm coupling matrix
        (no APC).

    Shallow copies of the underlying arrays so the consumer can treat them
    as read-only without mutating analyze_family's internal state.
    """
    averaged_apc: dict
    mi_matrix: np.ndarray
    dca_matrix: np.ndarray


@dataclass
class AnalyzeFamilyResult:
    """Structured return type for analyze_family when ``return_matrices=True``.

    * ``summary`` -- the per-method dict callers consume via
      the default ``return_matrices=False`` path.
    * ``matrices`` -- the ``AnalyzeFamilyMatrices`` dataclass above, or
      ``None`` when ``return_matrices=False`` (never populated in that
      mode to keep the default path zero-regression).
    """
    summary: dict
    matrices: AnalyzeFamilyMatrices | None = None


def _log(msg: str, verbose: bool) -> None:
    """Write a progress message to stderr when verbose is set.

    Same helper as in scripts/run_msa_visualization.py.
    """
    if verbose:
        print(msg, file=sys.stderr)


def _parse_contacts(path: str) -> np.ndarray:
    """Parse a two-column TSV of contact pairs (0-indexed i j) into an [N, 2] int64 array.

    Skips blank lines and comment lines beginning with '#'. Crashes loudly
    (ValueError) on malformed rows or an empty file — no silent handling.

    Args:
        path: Path to a TSV file with two whitespace-separated integer columns.
    Returns:
        np.ndarray of shape [N, 2] dtype np.int64.
    Raises:
        ValueError: If any non-blank, non-comment row has fewer than 2 columns,
            or if the file yields zero valid pairs.
    """
    pairs: list[tuple[int, int]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(
                    f"Contacts TSV line has fewer than 2 columns: {line!r}"
                )
            pairs.append((int(parts[0]), int(parts[1])))
    if not pairs:
        raise ValueError(f"Contacts file {path!r} contains no valid contact pairs")
    return np.array(pairs, dtype=np.int64)


def _precision_at_k(matrix: np.ndarray, contacts: np.ndarray, k: int | None) -> float:
    """Precision@K over upper-triangle pairs.

    Mirrors nucleicbert.coevolution.visualization._precision_at_k verbatim — inlined
    here to avoid importing a private function from the visualization module.

    Args:
        matrix: [L, L] averaged, APC-corrected coupling matrix.
        contacts: [N, 2] int array of known (i, j) contact pairs, 0-indexed.
        k: Number of top-scoring upper-triangle pairs to check. When None,
            defaults to min(L, n_pairs) for this matrix.
    Returns:
        hits / k as a Python float in [0, 1].
    """
    L = matrix.shape[0]
    triu_i, triu_j = np.triu_indices(L, k=1)
    vals = matrix[triu_i, triu_j]
    n_pairs = len(vals)
    k_use = resolve_top_k(n_pairs, k, default_length=L)
    if k_use < 1:
        raise ValueError(f"k must be in [1, {n_pairs}]; got {k_use}")
    # NaN cells sort to the bottom.
    vals = np.where(np.isnan(vals), -np.inf, vals)
    top_k_pos = np.argsort(vals)[-k_use:]
    contact_set: set[tuple[int, int]] = set()
    for c in contacts:
        contact_set.add((int(c[0]), int(c[1])))
        contact_set.add((int(c[1]), int(c[0])))
    hits = sum(
        1 for pos in top_k_pos
        if (int(triu_i[pos]), int(triu_j[pos])) in contact_set
    )
    return float(hits) / float(k_use)


def _compact_to_sequence_support(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compact an aligned matrix to the current sequence's non-gap support."""
    M = np.asarray(matrix, dtype=np.float32)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"Expected a 2D square matrix; got shape {M.shape}")

    row_keep = np.isfinite(M).any(axis=1)                # [L]
    col_keep = np.isfinite(M).any(axis=0)                # [L]
    if not np.array_equal(row_keep, col_keep):
        raise ValueError("non-gap row/column masks do not match")

    keep_idx = np.flatnonzero(row_keep)                  # [L_deg]
    compact = M[np.ix_(keep_idx, keep_idx)].astype(np.float32, copy=False)
    n_pairs = compact.shape[0] * (compact.shape[0] - 1) // 2
    if n_pairs < 2:
        raise ValueError(
            f"compaction left only {n_pairs} upper-triangle pair(s); need at least 2 to score"
        )
    return compact, keep_idx


def _compute_ensemble_per_seq(
    per_seq: dict[str, list[np.ndarray]],
) -> list[np.ndarray]:
    """Per-sequence mean-rank ensemble of post-APC logprob/mutation/jsd matrices.

    For each MSA sequence i, compute:
        ensemble[i] = scatter_back_to_full(
            mean_over_methods(_average_rank(apc(M_method[i])[upper_tri_finite]))
        )
    where the mean-rank is computed over the upper-triangle finite values of
    each method's per-seq APC'd matrix, and the result is scattered back to
    [L_msa, L_msa] with NaN at gap positions (the same support as the input
    matrices).

    Per-seq mean-rank, threaded as a 4th method.
    Operates on POST-APC inputs.
    Uses ``comparison._average_rank`` (tie-aware)
        not ``numpy.argsort`` (ordinal) to match the project's Spearman
        semantics.
    Asserts the finite mask is identical across
        methods (all 3 per-seq matrices come from the same MSA sequence so the
        gap support matches; a future divergence would crash here with a clear
        message).

    Args:
        per_seq: dict[method -> list[np.ndarray [L_msa, L_msa] float32 with
            NaN at gaps]] with REQUIRED keys "logprob", "mutation", "jsd".
            Other keys are ignored (epistasis stays separate).

    Returns:
        List of N arrays of shape [L_msa, L_msa] dtype float32 — the per-seq
        ensemble matrices. Each is symmetric on its finite support; NaN
        rows/cols match the union of NaN positions in the 3 input matrices.
    """
    required = ("logprob", "mutation", "jsd")
    for key in required:
        if key not in per_seq:
            raise ValueError(
                f"_compute_ensemble_per_seq: per_seq missing required method '{key}'; "
                f"got keys {list(per_seq.keys())}"
            )
    n_seqs = len(per_seq["logprob"])
    if not all(len(per_seq[k]) == n_seqs for k in required):
        raise ValueError(
            "_compute_ensemble_per_seq: method lists have mismatched lengths: "
            f"{ {k: len(per_seq[k]) for k in required} }"
        )

    ensemble: list[np.ndarray] = []
    for i in range(n_seqs):
        # APC each per-seq matrix (post-APC inputs feed mean-rank).
        M_lp = apply_apc(per_seq["logprob"][i]).astype(np.float32)
        M_mu = apply_apc(per_seq["mutation"][i]).astype(np.float32)
        M_js = apply_apc(per_seq["jsd"][i]).astype(np.float32)

        L = M_lp.shape[0]
        if M_mu.shape != (L, L) or M_js.shape != (L, L):
            raise ValueError(
                f"_compute_ensemble_per_seq seq {i}: shape mismatch "
                f"logprob={M_lp.shape} mutation={M_mu.shape} jsd={M_js.shape}"
            )

        # Assert finite mask is identical across the 3 methods.
        finite_lp = np.isfinite(M_lp)
        finite_mu = np.isfinite(M_mu)
        finite_js = np.isfinite(M_js)
        if not (
            np.array_equal(finite_lp, finite_mu)
            and np.array_equal(finite_lp, finite_js)
        ):
            raise ValueError(
                f"_compute_ensemble_per_seq seq {i}: NaN mask divergence across methods. "
                f"All 3 should share gap support; got "
                f"logprob_n_finite={int(finite_lp.sum())} "
                f"mutation_n_finite={int(finite_mu.sum())} "
                f"jsd_n_finite={int(finite_js.sum())}"
            )

        # Upper-triangle finite values feed the rank computation.
        iu = np.triu_indices(L, k=1)  # excludes diagonal; symmetric matrices have no info on diag
        finite_pairs = finite_lp[iu]  # bool [n_pairs]
        n_finite = int(finite_pairs.sum())

        # Initialize result with NaN; fill upper-tri finite values; symmetrize.
        ensemble_mat = np.full((L, L), np.nan, dtype=np.float32)

        if n_finite >= 2:
            # Extract finite values from each method, compute average ranks, mean.
            v_lp = M_lp[iu][finite_pairs]
            v_mu = M_mu[iu][finite_pairs]
            v_js = M_js[iu][finite_pairs]
            r_lp = _average_rank(v_lp)
            r_mu = _average_rank(v_mu)
            r_js = _average_rank(v_js)
            mean_rank = (r_lp + r_mu + r_js) / 3.0  # float64
            # Scatter back into upper-triangle finite positions.
            ui = iu[0][finite_pairs]
            uj = iu[1][finite_pairs]
            ensemble_mat[ui, uj] = mean_rank.astype(np.float32)
            ensemble_mat[uj, ui] = mean_rank.astype(np.float32)  # symmetrize

        ensemble.append(ensemble_mat)

    return ensemble


def _save_per_seq_couplings(
    per_seq: dict[str, list[np.ndarray]],
    output_dir: Path,
    msa_path,
) -> Path:
    """Atomically write per-sequence coupling matrices to ``per_seq_couplings.npz``.

    Stacks each method's per-sequence list ``[N np.ndarrays of shape
    [L_msa, L_msa]]`` into a single ``[N, L_msa, L_msa]`` float32 array and
    saves the result alongside a ``_meta`` JSON header. NaN gap markers
    survive the stack. Mirrors the ``attention_couplings.npz`` writer in
    Stage 6.6 byte-shape: ``.tmp.npz`` -> integrity stat -> ``Path.replace``,
    BaseException unlink-on-failure.

    The ``logprob``/``mutation``/``jsd``/``epistasis`` arrays are the raw
    pre-APC scatter-back outputs of ``CouplingScorer`` (apply_apc downstream
    if needed). The ``ensemble`` entry, when present, is post-APC mean-rank.
    The meta header's ``per_method_apc_state`` map records
    this distinction explicitly so consumers do not double-APC the ensemble.
    """
    if not per_seq:
        raise ValueError("_save_per_seq_couplings: per_seq is empty")
    output_dir = Path(output_dir)
    npz_path = output_dir / "per_seq_couplings.npz"
    npz_part = npz_path.with_suffix(npz_path.suffix + ".tmp.npz")

    # Stack each method's list into [N, L_msa, L_msa] float32. np.stack raises
    # cleanly on shape mismatch (fail loudly).
    npz_arrays: dict[str, np.ndarray] = {}
    for method, mats in per_seq.items():
        if not mats:
            #! Empty list = no per-seq matrices for this method; saving an
            #  empty stack would produce a [0, 0, 0] array that is hard to
            #  reload meaningfully. Skip silently after a stderr trace so
            #  consumers see why a method is missing from the .npz.
            sys.stderr.write(
                f"_save_per_seq_couplings: method {method!r} has empty list — skipped\n"
            )
            continue
        npz_arrays[method] = np.stack(
            [np.asarray(m, dtype=np.float32) for m in mats], axis=0,
        )

    if not npz_arrays:
        raise ValueError(
            "_save_per_seq_couplings: every method's per-seq list is empty; "
            "nothing to write"
        )

    # Per-method APC state — see docstring. Pre-APC for the four MLM methods
    # (raw CouplingScorer outputs). Post-APC for ensemble (mean-rank operates
    # on APC'd inputs by construction).
    apc_state = {
        m: ("post_apc_mean_rank" if m == "ensemble" else "pre_apc_raw")
        for m in npz_arrays
    }
    n, L = next(iter(npz_arrays.values())).shape[:2]
    meta_header = {
        "schema_version": "per-seq-couplings/1.0",
        "n_seqs": int(n),
        "L_msa": int(L),
        "msa_path": str(msa_path),
        "methods": sorted(npz_arrays.keys()),
        "per_method_apc_state": apc_state,
        "gap_marker": "nan",
        "dtype": "float32",
    }
    meta_array = np.array(json.dumps(meta_header, sort_keys=True))

    try:
        np.savez_compressed(npz_part, _meta=meta_array, **npz_arrays)
        if npz_part.stat().st_size == 0:
            raise RuntimeError(
                f"per_seq_couplings.npz integrity check failed "
                f"(zero bytes after savez_compressed) for {npz_path}"
            )
        npz_part.replace(npz_path)
    except BaseException:
        try:
            npz_part.unlink()
        except FileNotFoundError:
            pass
        raise
    return npz_path


def analyze_family(
    scorer,
    msa_path,
    output_dir,
    *,
    contacts_path=None,
    top_k=None,
    include_epistasis=False,
    verbose=False,
    score_fn=None,
    baselines_cache: Path | None = None,
    apc_ablation_methods: list[str] | None = None,
    null_traces: dict | None = None,
    calibration_bins: int = 10,
    shuffle_seed: int | None = None,
    return_matrices: bool = False,
    # Opt-in attention extraction + plot.
    attention_analysis: bool = False,
    attention_sample_size: int = 32,
    # MARS training-similarity analysis kwargs.
    mars_index_path: str | Path | None = None,
    novel_threshold: float = 0.3,
    violin_color_mars: bool = False,
    mars_index: object | None = None,
    # Minimum sequence separation for headline metrics.
    # Library default is 1 (preserves original behaviour and small-MSA tests);
    # the production CLI in scripts/run_pipeline.py defaults --min-sep to 6,
    # which mirrors the existing precision_stratified "short" cutoff and
    # excludes the diagonal-band local-LM bias that dominates MLM couplings
    # at |i-j| <= 5.
    min_sep: int = 1,
    # Optional per-sequence MLM coupling matrix persistence. When True, write
    # `per_seq_couplings.npz` into output_dir alongside the existing aggregate
    # plots / visualization_summary.json. Default False keeps the pre-existing
    # zero-extra-write behaviour (only the averaged matrices feed plots).
    save_per_seq_matrices: bool = False,
    # Subset of MLM methods to compute. Default ("logprob", "jsd") drops the
    # ~3·L²-forwards mutation substitution sweep (≈4× speedup on large
    # families) while keeping JSD essentially free — the L² double-masked
    # forwards are already needed for logprob and reused via the cached
    # tensor inside score_msa. Pass ("logprob", "mutation", "jsd") to restore
    # the pre-flag behaviour (also re-enables the per-seq mean-rank ensemble,
    # which requires all three methods to be present).
    methods: tuple[str, ...] | list[str] = ("logprob", "jsd"),
):
    """Run per-family MI/DCA baselines + MLM scoring + plots for one MSA.

    Returns the vis_summary dict that is also written to
    ``{output_dir}/visualization_summary.json``. Writes 6 PNGs (logprob.png, mutation.png, jsd.png,
    spearman_r.png, topk_overlap.png, summary.png) + CSV companions +
    visualization_summary.json into output_dir.

    Authoritative PNG filename list:
    tests/test_script_msa_visualization.py.

    Args:
        scorer: A pre-built ``nucleicbert.coevolution.CouplingScorer`` instance
            (caller loads the model once).
        msa_path: Path to an aligned FASTA (``Path | str``).
        output_dir: Directory to write PNGs / CSVs / JSON (``Path | str``).
            Created if missing.
        contacts_path: Optional path to a two-column TSV of known contact pairs
            (0-indexed ``i\\tj``). When supplied, every method entry in the
            returned dict gains a ``precision_at_k`` float key.
        top_k: Top-K comparison size. Default ``None`` resolves per matrix to
            ``min(L_eff, n_pairs)`` where ``L_eff`` is the effective matrix side
            length for that comparison. Explicit values must satisfy
            ``1 <= top_k <= n_pairs``; per-sequence gapped comparisons use the
            compacted ungapped matrix shape.
        include_epistasis: When True, epistasis is included in the per-sequence
            scoring loop (expensive; O(L^2 * |A|^2) per sequence).
        verbose: When True, progress messages are emitted to stderr.
        score_fn: Optional zero-arg callable returning a dict in the same shape
            as score_msa's output (``{"logprob": [N arrays], "mutation": [...],
            "jsd": [...], "epistasis"?: [...]}``). When provided, analyze_family
            invokes ``score_fn()`` INSTEAD of its default
            ``score_msa(msa_path, scorer, ...)`` call. Callers
            (e.g. scripts/run_pipeline.py) supply a closure that calls
            ``score_msa_multi_gpu`` when ``--num-gpus >= 1``. When None
            (default), analyze_family uses its internal single-device
            score_msa path unchanged — existing callers see no behavior change.
        baselines_cache: Optional ``Path | None`` — when set, ``MSABaselines``
            reads from this file if it exists and matches the header, else
            writes after compute. See
            ``nucleicbert.coevolution.baselines_cache`` for the cache format
            Default ``None`` disables caching.
            Orthogonal to ``score_fn``.
        apc_ablation_methods: Optional list of BERT method names to render as
            apc_ablation_{method}.png files in the Stage 6.5 orchestrator block.
            None (default) renders one PNG per key in averaged_apc ("all"
            default). Explicit list (e.g., ["jsd"]) restricts rendering.
            Invalid method names raise ValueError from plot_apc_ablation.
        null_traces: Optional dict used by the dual-pass
            ``--shuffle-columns`` mode. When non-None and the
            real pass is being analyzed, this dict must contain key
            ``"averaged_apc"`` mapping BERT method names to shuffled-pass
            post-APC matrices; plot_pr_roc overlays dashed null traces on the
            real pass's pr_roc.png. The shuffled pass itself (inner
            analyze_family call from the CLI dual-pass orchestrator) MUST
            pass ``null_traces=None`` so it does not overlay itself.
            Default None.
        calibration_bins: Number of equal-count bins for plot_calibration
            Default 10. Must be >= 2. ValueError
            propagates from plot_calibration if < 2.
        shuffle_seed: Optional int passed by the CLI dual-pass orchestrator
            for observability. analyze_family itself is single-pass and agnostic --
            the CLI owns the shuffled-FASTA write and passes the permuted
            path as ``msa_path``. Recorded in a verbose log line when
            non-None; otherwise unused internally. Default None.
        return_matrices: When True, analyze_family returns an
            ``AnalyzeFamilyResult`` dataclass with
            ``summary`` (the per-method dict) and ``matrices``
            (``AnalyzeFamilyMatrices`` with public fields ``averaged_apc``,
            ``mi_matrix``, ``dca_matrix``). When False (default), returns
            the bare summary dict. Used by the CLI dual-pass orchestrator to thread
            null-pass matrices into the real pass's plot_pr_roc
            ``null_traces`` kwarg via ``result.matrices.averaged_apc``.
        attention_analysis: When True, after Stage 6.5 a new Stage 6.6 block runs
            attention extraction (compute_attention_couplings) + NPZ atomic write
            + plot_attention_per_layer. Default False skips this stage
            entirely (default code path unchanged).
        attention_sample_size: Number of MSA sequences to extract attention from
            Default 32 matches CouplingScorer.batch_size. Values larger
            than n_seqs are clamped inside compute_attention_couplings with a
            stderr log naming both values. Ignored when attention_analysis=False.
        mars_index_path: When set, after Stage 6.6 a new Stage 6.7 block runs
            MARS k-mer Jaccard nearest-neighbour analysis: loads the
            index from PATH, computes per-MSA-seq distance, writes
            training_similarity.csv, calls plot_accuracy_vs_similarity. Default
            None skips this stage entirely (default code path unchanged).
        novel_threshold: Opaque pass-through float; analyze_family does NOT
            consume it. Used by build_novel_subset_summary at the rank-0
            tier-level rollup point. Default 0.3.
        violin_color_mars: When True AND mars_index_path is not None, the
            Stage 6.7 block re-renders spearman_r.png and topk_overlap.png
            via plot_distributions(point_colors=...) with viridis colormap
            (replaced on disk; same filenames). Default False.
        mars_index: Optional pre-loaded index dict (avoids reloading the
            multi-GB NPZ once per family in tier loops; populated by the
            orchestrator once per rank). When non-None, takes precedence
            over mars_index_path. Default None.
        save_per_seq_matrices: When True, write
            ``{output_dir}/per_seq_couplings.npz`` with one ``[N, L_msa, L_msa]``
            float32 array per method present in the per-sequence dict
            (``logprob``, ``mutation``, ``jsd``, plus ``ensemble`` and/or
            ``epistasis`` when computed). Gap rows/cols carry NaN; the
            ``logprob``/``mutation``/``jsd``/``epistasis`` arrays are pre-APC
            scatter-back outputs of CouplingScorer (apply_apc downstream if
            needed); ``ensemble`` is the post-APC mean-rank
            since it is only definable on APC'd inputs. Atomic write
            (``.tmp.npz`` -> ``replace``) and a ``_meta`` JSON header mirror
            the ``attention_couplings.npz`` writer in Stage 6.6. Default
            False keeps the pre-existing single-aggregate-write behaviour.

    Returns:
        By default (``return_matrices=False``) a ``vis_summary`` dict with
        shape
        ``{method: {"spearman_r": {"mean", "std"}, "topk_overlap": {"mean", "std"}, "precision_at_k"?: float}}``
        where ``method`` is one of ``{logprob, mutation, jsd}`` (plus
        ``epistasis`` when ``include_epistasis=True``). When
        ``return_matrices=True`` returns an ``AnalyzeFamilyResult`` with
        the same dict under ``.summary`` plus an ``AnalyzeFamilyMatrices``
        under ``.matrices``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Observability: shuffle_seed is recorded-but-not-consumed
    # by analyze_family (the CLI pre-writes the shuffled MSA and passes the
    # permuted path as msa_path). Logging it here makes --verbose
    # runs self-documenting across the dual-pass orchestration.
    if shuffle_seed is not None:
        _log(
            f"  shuffle_seed recorded: {shuffle_seed} (CLI pre-shuffled MSA)",
            verbose,
        )

    # Stage 1 — MSA baselines (model/tokenizer/scorer already built by caller).
    _log(f"Computing MSA baselines from {msa_path}...", verbose)
    baselines = MSABaselines(msa_path, baselines_cache=baselines_cache)
    # MI is already APC-corrected inside compute_mi — do NOT apply_apc again.
    # DCA is used as-is (Frobenius norm, no APC).
    mi_matrix = baselines.compute_mi().astype(np.float32)
    dca_matrix = baselines.compute_pseudo_dca().astype(np.float32)

    # Stage 2 — per-sequence MLM scoring (NaN at gap positions, not APC-corrected).
    if score_fn is not None:
        _log(
            "Using caller-supplied score_fn strategy — skipping internal score_msa call.",
            verbose,
        )
        per_seq = score_fn()
    else:
        _log(
            f"Running per-sequence MLM scoring (score_msa, methods={tuple(methods)})...",
            verbose,
        )
        per_seq = score_msa(
            msa_path, scorer,
            include_epistasis=include_epistasis,
            methods=tuple(methods),
        )
    # per_seq: dict[method -> list[np.ndarray [L_msa, L_msa] float32 with NaN at gaps]]

    # Ensemble pre-pass — inject mean-rank ensemble as the 4th
    # method so the existing Stage 3 / Stage 4 / Stage 7 loops iterate it for
    # free. Skipped if any of {logprob, mutation, jsd}
    # is missing (e.g. caller-supplied score_fn returned a partial dict, or
    # the new ``methods`` selector dropped ``mutation`` for the ~4× speedup).
    # NaN-mask consistency assertion lives inside the helper; it
    # crashes loudly with a clear message if a future change makes per-method
    # gap supports diverge.
    if all(k in per_seq for k in ("logprob", "mutation", "jsd")):
        per_seq["ensemble"] = _compute_ensemble_per_seq(per_seq)
        _log("Computed per-sequence mean-rank ensemble.", verbose)
    else:
        _log(
            "Skipping mean-rank ensemble — requires logprob+mutation+jsd; "
            f"present: {sorted(per_seq.keys())}",
            verbose,
        )

    # Stage 2.5 — optional persistence of per-sequence coupling matrices.
    # Runs BEFORE Stage 3's per-seq APC so the saved logprob/mutation/jsd/
    # epistasis arrays are the raw scatter-back outputs of CouplingScorer
    # (apply_apc downstream if desired). The ensemble entry, when present,
    # is post-APC by construction (mean-rank operates on APC'd
    # inputs) — the meta header records this distinction so consumers do
    # not double-APC the ensemble.
    if save_per_seq_matrices:
        _log("Writing per_seq_couplings.npz...", verbose)
        _save_per_seq_couplings(per_seq, output_dir, msa_path)

    methods = list(per_seq.keys())

    # Stage 3 — per-seq APC + per-seq metrics dict with the
    # exact nesting expected by plot_distributions: [metric][method][baseline] = list[float].
    per_seq_metrics: dict[str, dict[str, dict[str, list[float]]]] = {
        "spearman_r":  {m: {"mi": [], "dca": []} for m in methods},
        "topk_overlap": {m: {"mi": [], "dca": []} for m in methods},
    }
    for method, matrices in per_seq.items():
        for seq_index, M_raw in enumerate(matrices):
            # Per-sequence APC on the MLM matrix BEFORE comparison.
            M = apply_apc(M_raw).astype(np.float32)
            try:
                compact_M, keep_idx = _compact_to_sequence_support(M)
                compact_mi = mi_matrix[np.ix_(keep_idx, keep_idx)].astype(np.float32, copy=False)
                compact_dca = dca_matrix[np.ix_(keep_idx, keep_idx)].astype(np.float32, copy=False)
                # Compute candidate-pair count under the
                # min_sep filter so top-K resolves consistently across the
                # sub-matrix support and the metric scope.
                L_compact = int(compact_M.shape[0])
                seq_n_pairs = int(np.triu_indices(L_compact, k=int(min_sep))[0].size)
                if seq_n_pairs < 2:
                    raise ValueError(
                        f"min_sep={min_sep} leaves only {seq_n_pairs} upper-triangle "
                        f"pairs at L={L_compact}; need at least 2 for ranking."
                    )
                seq_k = resolve_top_k(
                    seq_n_pairs,
                    top_k,
                    default_length=L_compact,
                )
                per_seq_metrics["spearman_r"][method]["mi"].append(
                    float(spearman_r(compact_M, compact_mi, min_sep=int(min_sep)))
                )
                per_seq_metrics["spearman_r"][method]["dca"].append(
                    float(spearman_r(compact_M, compact_dca, min_sep=int(min_sep)))
                )
                per_seq_metrics["topk_overlap"][method]["mi"].append(
                    float(topk_overlap(compact_M, compact_mi, seq_k, min_sep=int(min_sep)))
                )
                per_seq_metrics["topk_overlap"][method]["dca"].append(
                    float(topk_overlap(compact_M, compact_dca, seq_k, min_sep=int(min_sep)))
                )
            except ValueError as exc:
                raise ValueError(f"{method} sequence {seq_index}: {exc}") from exc

    # Stage 4 — average per-method matrices, then APC the averaged result.
    _log("Averaging per-sequence matrices...", verbose)
    averaged = average_matrices(per_seq)
    averaged_apc: dict[str, np.ndarray] = {
        m: apply_apc(mat).astype(np.float32) for m, mat in averaged.items()
    }

    # Stage 5 — contacts (optional).
    contacts = _parse_contacts(contacts_path) if contacts_path is not None else None

    # Stage 6 — plots. Returned Path lists are not retained (metrics-only JSON).
    _log("Writing heatmaps...", verbose)
    plot_heatmaps(
        averaged_apc, str(output_dir),
        contacts=contacts, top_k=top_k, min_sep=int(min_sep),
    )
    _log("Writing distribution plots...", verbose)
    plot_distributions(per_seq_metrics, str(output_dir))

    # Build summary_stats shape for plot_summary: [method][baseline][metric] = {mean, std}.
    summary_stats: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for method in methods:
        summary_stats[method] = {}
        for baseline in ("mi", "dca"):
            summary_stats[method][baseline] = {}
            for metric in ("spearman_r", "topk_overlap"):
                vals = per_seq_metrics[metric][method][baseline]
                summary_stats[method][baseline][metric] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
    _log("Writing summary bar chart...", verbose)
    plot_summary(
        summary_stats,
        str(output_dir),
        contacts=contacts,
        matrices=averaged_apc if contacts is not None else None,
        k=top_k,
        min_sep=int(min_sep),
    )

    # Stage 6.5 — per-family publication plots.
    # Binding sources at this seam (verified against pipeline.py Stage 1-6 above):
    #   - `averaged` (PRE-APC, dict[method -> [L, L]]) bound in Stage 4 via
    #     `averaged = average_matrices(per_seq)` and persists through Stage 6.5
    #     unchanged. NOT mutated by Stage 4's dict-comprehension that
    #     builds averaged_apc from it.
    #   - `averaged_apc` (POST-APC, dict[method -> [L, L]]) built as a fresh
    #     dict in Stage 4 -- safe to pass BOTH averaged and averaged_apc to
    #     plot_apc_ablation without aliasing concerns.
    #   - `mi_matrix` bound in Stage 1 via baselines.compute_mi() -- already
    #     APC-corrected inside MSABaselines. Pass raw.
    #   - `dca_matrix` bound in Stage 1 via baselines.compute_pseudo_dca() --
    #     Frobenius norm, no APC. Pass raw.
    # Imports are FUNCTION-LOCAL to keep pipeline.py module-top matplotlib-free
    # (lazy-import discipline).
    from nucleicbert.coevolution.visualization_extras import (
        plot_triptych,
        plot_apc_ablation,
        plot_method_correlation,
        plot_paired_scatter,
        plot_pr_roc,
        plot_precision_stratified,
        plot_calibration,
    )
    # Resolve top-K ONCE per family so every hit/miss overlay (heatmaps,
    # triptych panels, APC ablation panels) agrees with summary.png precision@K
    # (hit count == precision@K * K invariant).
    _L = next(iter(averaged_apc.values())).shape[0]
    _n_upper = _L * (_L - 1) // 2
    _resolved_top_k = resolve_top_k(_n_upper, top_k, default_length=_L)
    _log("Writing triptych plots...", verbose)
    plot_triptych(
        averaged_apc, mi_matrix, dca_matrix, str(output_dir),
        contacts=contacts, top_k=_resolved_top_k, min_sep=int(min_sep),
    )
    # Distance-stratified APC for the MLM ablation panel.
    # Subtracts the band-mean per |i-j|, removing the diagonal-band local-LM
    # bias that ordinary column-mean APC cannot. Only computed for the
    # MLM-derived methods present in `averaged`; MI/DCA aren't part of the
    # apc_ablation panels.
    averaged_dist_apc = {
        m: apply_distance_apc(mat).astype(np.float32)
        for m, mat in averaged.items()
    }
    _log("Writing APC ablation plots...", verbose)
    plot_apc_ablation(
        averaged, averaged_apc, str(output_dir),
        methods=apc_ablation_methods, contacts=contacts, top_k=_resolved_top_k,
        averaged_dist_apc=averaged_dist_apc,
        min_sep=int(min_sep),
    )
    # method_correlation is contacts-independent (3x3 symmetric
    # Spearman grid over averaged_apc); always-on path.
    _log("Writing method-correlation heatmap...", verbose)
    plot_method_correlation(averaged_apc, str(output_dir))
    # paired_scatter reads per_seq_metrics only; contacts-independent.
    _log("Writing paired scatter...", verbose)
    plot_paired_scatter(per_seq_metrics, str(output_dir))
    # PR + ROC curves per family. Contacts-gated --
    # PR/ROC has no positives without contacts so the call is skipped when
    # contacts_path was not supplied. `mi_matrix` + `dca_matrix` are the
    # Stage-1 named locals (already APC-free for DCA, APC'd for MI);
    # `averaged_apc` is the Stage-4 POST-APC dict. `null_traces`
    # is opaque to analyze_family and is forwarded verbatim for the real
    # pass overlay; the shuffled pass passes None.
    if contacts is not None:
        _log("Writing PR/ROC curves...", verbose)
        plot_pr_roc(
            averaged_apc, mi_matrix, dca_matrix, contacts, str(output_dir),
            null_traces=null_traces,
        )
        _log("Writing distance-stratified Precision@K...", verbose)
        plot_precision_stratified(
            averaged_apc, mi_matrix, dca_matrix, contacts, str(output_dir),
        )
        _log("Writing calibration diagram...", verbose)
        plot_calibration(
            averaged_apc, mi_matrix, dca_matrix, contacts, str(output_dir),
            n_bins=calibration_bins,
        )

    # ---------------------------------------------------------------------
    # Stage 6.6 — attention extraction + plot.
    # Lands between Stage 6.5 (publication plots) and Stage 7
    # (vis_summary write). Default attention_analysis=False
    # is a no-op (callers that do not opt in see no change).
    #
    # Imports are FUNCTION-LOCAL to keep pipeline.py module-top torch-free
    # AND matplotlib-free (lazy-import discipline).
    # ---------------------------------------------------------------------
    if attention_analysis:
        # Function-local imports — see comment block above.
        from nucleicbert.coevolution.attention import compute_attention_couplings
        from nucleicbert.coevolution.visualization_extras import plot_attention_per_layer
        import json as _json

        _log("Running attention extraction...", verbose)
        attention_apc = compute_attention_couplings(
            scorer, msa_path, sample_size=attention_sample_size,
        )
        # The function clamps sample_size internally and emits a
        # stderr log naming requested + clamped. We re-derive n_samples_used
        # from the actual seq count so _meta.json captures it accurately.
        seqs_for_clamp = parse_aligned_fasta(msa_path)
        n_samples_used = min(attention_sample_size, len(seqs_for_clamp))

        # ----- attention_couplings.npz atomic write -----
        # Mirrors baselines_cache.save byte-shape verbatim:
        #   .tmp.npz -> integrity stat -> Path.replace, BaseException cleanup.
        npz_path = Path(output_dir) / "attention_couplings.npz"
        npz_part = npz_path.with_suffix(npz_path.suffix + ".tmp.npz")
        # Keys: stringified "layer_{l}_head_{h}". "_meta" is
        # reserved by baselines_cache convention; our keys cannot collide.
        npz_arrays = {
            f"layer_{l}_head_{h}": v
            for (l, h), v in attention_apc.items()
        }
        # _meta 0-d JSON header for forward-compatibility (adopts the
        # baselines_cache.save convention).
        npz_header = {
            "schema_version": "attention-couplings/1.0",
            "n_layers": len({l for (l, h) in attention_apc.keys()}),
            "n_heads": max(h for (l, h) in attention_apc.keys()) + 1,
            "n_samples_used": int(n_samples_used),
            "sample_size_requested": int(attention_sample_size),
            "aggregation": "abs_aij_plus_abs_aji_then_nanmean_over_seqs",
            "apc_applied": True,
        }
        meta_array = np.array(_json.dumps(npz_header, sort_keys=True))
        try:
            np.savez_compressed(npz_part, _meta=meta_array, **npz_arrays)
            if npz_part.stat().st_size == 0:
                raise RuntimeError(
                    f"Stage 6.6 attention_couplings.npz integrity check failed "
                    f"(zero bytes after savez_compressed) for {npz_path}"
                )
            npz_part.replace(npz_path)
        except BaseException:
            npz_part.unlink(missing_ok=True)
            raise
        _log(f"Wrote {npz_path} ({len(npz_arrays)} (layer, head) matrices)", verbose)

        # ----- plot_attention_per_layer -----
        _log("Writing per-layer attention plot...", verbose)
        plot_attention_per_layer(
            attention_apc, mi_matrix, dca_matrix, str(output_dir),
            sample_size_requested=int(attention_sample_size),
            n_samples_used=int(n_samples_used),
            npz_file="attention_couplings.npz",
        )

    # ---------------------------------------------------------------------
    # Stage 6.7 — MARS training-similarity analysis.
    # Lands between Stage 6.6 (attention) and Stage 7 (JSON write).
    # Default mars_index_path=None AND mars_index=None is a no-op (callers
    # that do not opt in see no behaviour change).
    #
    # Imports are FUNCTION-LOCAL to keep pipeline.py module-top torch-free
    # AND matplotlib-free (lazy-import discipline).
    # mars_index module is stdlib + numpy only (eager torch-free tier),
    # so its import does not pull torch / matplotlib.
    # ---------------------------------------------------------------------
    if mars_index_path is not None or mars_index is not None:
        from nucleicbert.coevolution.mars_index import load as _mars_load, query_distance
        from nucleicbert.coevolution.visualization_extras import (
            plot_accuracy_vs_similarity,
            _atomic_write_text,
        )
        from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta as _parse_aligned_fasta
        import io as _io
        import csv as _csv

        _log("Running MARS training-similarity analysis...", verbose)

        if mars_index is None:
            mars_index = _mars_load(mars_index_path)
        k = int(mars_index["_meta"]["k"])

        msa_seqs = _parse_aligned_fasta(msa_path)
        n_seqs = len(msa_seqs)
        mars_distances = np.empty(n_seqs, dtype=np.float64)
        accession = Path(output_dir).name
        for i, seq in enumerate(msa_seqs):
            # Degap inline (mars_index._normalize handles it but we need length-check
            # for the stderr log).
            degapped = seq.replace("-", "").replace(".", "")
            if len(degapped) < k:
                sys.stderr.write(
                    f"[{accession}] sequence_idx={i}: degapped length {len(degapped)} < k={k}; setting distance = 1.0\n"
                )
                mars_distances[i] = 1.0
            else:
                dist, _nearest_id = query_distance(mars_index, seq)
                mars_distances[i] = float(dist)

        # ----- training_similarity.csv (atomic-write) -----
        buf = _io.StringIO()
        writer = _csv.DictWriter(
            buf, fieldnames=["sequence_idx", "distance_to_nearest_mars_seq"],
        )
        writer.writeheader()
        for i in range(n_seqs):
            writer.writerow({
                "sequence_idx": i,
                "distance_to_nearest_mars_seq": f"{mars_distances[i]:.6f}",
            })
        similarity_csv_path = Path(output_dir) / "training_similarity.csv"
        _atomic_write_text(similarity_csv_path, buf.getvalue(), tmp_suffix=".tmp.csv")
        _log(f"Wrote {similarity_csv_path}", verbose)

        # ----- plot_accuracy_vs_similarity -----
        plot_accuracy_vs_similarity(
            per_seq_metrics, mars_distances, str(output_dir),
        )
        _log(f"Wrote {Path(output_dir) / 'accuracy_vs_similarity.png'}", verbose)

        # ----- violin_color_mars overlay -----
        # When set, REPLACE existing spearman_r.png + topk_overlap.png with
        # viridis-coloured strip-plot overlay (replaced on disk).
        if violin_color_mars:
            from nucleicbert.coevolution.visualization import plot_distributions as _plot_distributions_mars
            # Apply same MARS-distance vector to every method present in the
            # per_seq_metrics dict (per-seq MARS distance is independent of
            # which method's violin we are overlaying).
            point_colors = {
                method: mars_distances
                for method in per_seq_metrics["spearman_r"].keys()
            }
            _plot_distributions_mars(
                per_seq_metrics, str(output_dir),
                point_colors=point_colors,
            )
            _log(
                "Re-rendered spearman_r.png + topk_overlap.png with viridis MARS overlay",
                verbose,
            )

    # Stage 7 — visualization_summary.json.
    # Per-baseline nested shape: vis[method][baseline][metric] = {mean, std} where
    # baseline ∈ {"mi", "dca"}. precision_at_k stays top-level-per-method because
    # the averaged APC'd coupling matrix is shared across baselines.
    # summary_stats (built in Stage 6 above) already has the target shape;
    # this stage serializes it. No version field.
    vis_summary: dict[str, dict] = {}
    for method in methods:
        vis_summary[method] = {}
        for baseline in ("mi", "dca"):
            # Each baseline bucket is the per-baseline {metric: {mean, std}} dict
            # that summary_stats already holds. Direct assignment — no remap.
            vis_summary[method][baseline] = summary_stats[method][baseline]
        if contacts is not None:
            # Precision@K on the APC-corrected averaged matrix. Stays at the
            # vis[method] level (NOT inside any baseline bucket) — the averaged
            # matrix is shared across MI and DCA.
            mat = averaged_apc[method]
            try:
                vis_summary[method]["precision_at_k"] = float(
                    _precision_at_k(mat, contacts, top_k)
                )
            except ValueError as exc:
                raise ValueError(f"{method} precision_at_k: {exc}") from exc

    summary_path = output_dir / "visualization_summary.json"
    with summary_path.open("w") as f:
        json.dump(vis_summary, f, indent=2)
    _log(f"Wrote {summary_path}", verbose)

    if return_matrices:
        # Structured return with public dataclass fields,
        # NOT underscore-prefixed keys on the summary dict. Shallow copies
        # are safe -- consumer treats these as read-only.
        matrices = AnalyzeFamilyMatrices(
            averaged_apc={m: mat.copy() for m, mat in averaged_apc.items()},
            mi_matrix=mi_matrix.copy(),
            dca_matrix=dca_matrix.copy(),
        )
        return AnalyzeFamilyResult(summary=vis_summary, matrices=matrices)
    return vis_summary
