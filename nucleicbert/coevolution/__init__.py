"""Coevolution scoring for single-sequence MLMs.

Public API:
    CouplingScorer — computes MLM-derived L×L coupling matrices.
    MSABaselines — computes MSA-derived MI and pseudo-DCA matrices (NumPy only).
    apply_apc — Average Product Correction post-processing (shared by both).
    parse_aligned_fasta — public aligned-FASTA parser (stdlib-only, torch-free).
    spearman_r — Spearman rank correlation between two L×L matrices.
    topk_overlap — Top-K overlap between two L×L matrices.
    score_msa — per-sequence MSA scoring loop returning raw matrices.
    score_msa_multi_gpu — multi-GPU sharded variant of score_msa.
    average_matrices — nanmean across per-sequence matrices.
    fetch_rfam_msa — download Rfam Stockholm alignment by accession.
    load_tier_manifest — load curated tier JSON.
    stockholm_to_fasta — convert Stockholm to ACGUT- aligned FASTA + kept-cols array.
    parse_ss_cons — parse #=GC SS_cons dot-bracket into (i, j) contact tuples.
    filter_msa — filter MSA by min_seqs, max_gap_frac, max_sequences with atomic write.
    validate_aligned_fasta — equal-length validation with length-histogram diagnostic.
    compute_metadata — build per-family metadata dict with n_seqs/msa_length/gap_cols/m_eff.
    write_metadata — atomic JSON write with .tmp.json rename.
    plot_heatmaps — contact-map heatmaps per method with optional contacts overlay.
    plot_distributions — violin distribution plots of per-sequence metrics.
    plot_summary — grouped bar chart of mean ± std per method, + precision@K when contacts.
    plot_triptych — [BERT | MI | DCA] triptych heatmap.
    plot_apc_ablation — pre-APC vs post-APC 2-panel heatmap.
    plot_method_correlation — method-vs-method Spearman heatmap.
    plot_paired_scatter — per-sequence Spearman paired scatter.
    plot_pr_roc — PR + ROC curves per family with null control.
    plot_precision_stratified — distance-stratified Precision@K bars.
    plot_calibration — calibration / reliability diagram.

Lazy-import package surface:
    The torch-pulling symbols (CouplingScorer, score_msa, score_msa_multi_gpu,
    average_matrices) and matplotlib-pulling symbols (plot_heatmaps,
    plot_distributions, plot_summary) are resolved on first attribute access via
    PEP 562 ``__getattr__``. Importing this package does not eagerly drag torch
    into ``sys.modules``. The torch-free leaves (apc, fasta_utils, comparison,
    msa_baselines, download, prepare) remain eagerly imported because they are
    cheap and their absence at import time would surprise existing callers.

    Net effect: ``from nucleicbert.coevolution.download import fetch_rfam_msa``
    (run_pipeline's --download-only / --dry-run path) does not trigger a
    transitive ``import torch``, without changing any caller's API.
"""
# Order matters: fasta_utils, apc, comparison are torch-free leaves;
# msa_baselines depends on fasta_utils; download/prepare are torch-free
# but import these eagerly so existing callers (and `from .. import X`
# discovery) continue to work without surprise.
from nucleicbert.coevolution.fasta_utils import parse_aligned_fasta
from nucleicbert.coevolution.apc import apply_apc, apply_distance_apc
from nucleicbert.coevolution.comparison import spearman_r, topk_overlap
from nucleicbert.coevolution.msa_baselines import MSABaselines
from nucleicbert.coevolution.download import (
    fetch_rfam_msa,
    load_tier_manifest,
    stockholm_to_fasta,
    parse_ss_cons,
)
from nucleicbert.coevolution.prepare import (
    filter_msa,
    validate_aligned_fasta,
    compute_metadata,
    write_metadata,
)
# baselines_cache is torch-free (stdlib + numpy only),
# so it joins the eager tier alongside fasta_utils / apc / msa_baselines.
# MUST NOT be added to _LAZY_SYMBOLS -- eager import keeps it free of
# __getattr__ indirection for callers like MSABaselines.__init__.
from nucleicbert.coevolution import baselines_cache
# aggregate is torch-free (stdlib csv + json + pathlib only),
# joins the eager tier alongside baselines_cache. MUST NOT be added to
# _LAZY_SYMBOLS. Re-exports build_aggregate_summary at the package root.
from nucleicbert.coevolution.aggregate import (
    build_aggregate_summary,
    build_precision_summary,
    build_novel_subset_summary,
)
# _mpi is torch-free AND
# stdlib-only at import (mpi4py import is lazy inside _get_comm()). Joins
# the eager tier. MUST NOT be added to _LAZY_SYMBOLS — the module surface
# is already free of heavy deps at import time.
from nucleicbert.coevolution import _mpi
# mars_index is stdlib + numpy only (k-mer Jaccard inverted
# index + NPZ atomic save/load + nearest-neighbour query). Joins the eager
# tier alongside baselines_cache / aggregate / apc / fasta_utils.
# Registered here (eager, NOT in the lazy-symbol deferred-import dict)
# so login-node import of nucleicbert.coevolution stays torch / matplotlib free.
from nucleicbert.coevolution import mars_index

# Torch-pulling and matplotlib-pulling symbols are resolved lazily
# via PEP 562 __getattr__. They are NOT imported here at package-init time.
# Mapping of public symbol -> (submodule, attribute) pairs.
_LAZY_SYMBOLS: dict[str, tuple[str, str]] = {
    # torch-pulling (nucleicbert.coevolution.scorer + msa_scoring)
    "CouplingScorer": ("nucleicbert.coevolution.scorer", "CouplingScorer"),
    "score_msa": ("nucleicbert.coevolution.msa_scoring", "score_msa"),
    "score_msa_multi_gpu": ("nucleicbert.coevolution.msa_scoring", "score_msa_multi_gpu"),
    "average_matrices": ("nucleicbert.coevolution.msa_scoring", "average_matrices"),
    # matplotlib-pulling (visualization) — defer too, avoids pulling pyplot
    # into --download-only / --dry-run subprocess startup.
    "plot_heatmaps": ("nucleicbert.coevolution.visualization", "plot_heatmaps"),
    "plot_distributions": ("nucleicbert.coevolution.visualization", "plot_distributions"),
    "plot_summary": ("nucleicbert.coevolution.visualization", "plot_summary"),
    # Additional matplotlib-pulling plots — lazy tier.
    "plot_triptych": ("nucleicbert.coevolution.visualization_extras", "plot_triptych"),
    "plot_apc_ablation": ("nucleicbert.coevolution.visualization_extras", "plot_apc_ablation"),
    "plot_method_correlation": (
        "nucleicbert.coevolution.visualization_extras", "plot_method_correlation",
    ),
    "plot_paired_scatter": (
        "nucleicbert.coevolution.visualization_extras", "plot_paired_scatter",
    ),
    "plot_pr_roc": (
        "nucleicbert.coevolution.visualization_extras", "plot_pr_roc",
    ),
    "plot_precision_stratified": (
        "nucleicbert.coevolution.visualization_extras", "plot_precision_stratified",
    ),
    "plot_calibration": (
        "nucleicbert.coevolution.visualization_extras", "plot_calibration",
    ),
    # Matplotlib-pulling aggregate plots — lazy tier.
    "plot_spearman_boxplot":   ("nucleicbert.coevolution.aggregate_plots", "plot_spearman_boxplot"),
    "plot_precision_heatmap":  ("nucleicbert.coevolution.aggregate_plots", "plot_precision_heatmap"),
    "plot_meff_scatter":       ("nucleicbert.coevolution.aggregate_plots", "plot_meff_scatter"),
    # Torch-pulling attention extraction module.
    "compute_attention_couplings": (
        "nucleicbert.coevolution.attention", "compute_attention_couplings",
    ),
    # Matplotlib-pulling per-layer attention plot.
    "plot_attention_per_layer": (
        "nucleicbert.coevolution.visualization_extras", "plot_attention_per_layer",
    ),
    # Matplotlib-pulling per-family accuracy-vs-similarity scatter.
    "plot_accuracy_vs_similarity": (
        "nucleicbert.coevolution.visualization_extras", "plot_accuracy_vs_similarity",
    ),
}


def __getattr__(name: str):
    """PEP 562 lazy attribute resolution for torch / matplotlib isolation.

    Defers ``import torch`` (via scorer / msa_scoring) and matplotlib (via
    visualization) until the corresponding public symbol is actually read.
    Keeps the package's public API stable while making
    ``--download-only`` / ``--dry-run`` paths strictly torch-free.
    """
    target = _LAZY_SYMBOLS.get(name)
    if target is None:
        raise AttributeError(f"module 'nucleicbert.coevolution' has no attribute {name!r}")
    module_name, attr_name = target
    import importlib
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    # Cache on the package so subsequent lookups skip __getattr__.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy symbols in dir() for IDE / REPL discoverability."""
    return sorted(list(globals().keys()) + list(_LAZY_SYMBOLS.keys()))


__all__ = [
    "CouplingScorer",
    "MSABaselines",
    "apply_apc",
    "apply_distance_apc",
    "parse_aligned_fasta",
    "spearman_r",
    "topk_overlap",
    "score_msa",
    "score_msa_multi_gpu",
    "average_matrices",
    "plot_heatmaps",
    "plot_distributions",
    "plot_summary",
    "fetch_rfam_msa",
    "load_tier_manifest",
    "stockholm_to_fasta",
    "parse_ss_cons",
    "filter_msa",
    "validate_aligned_fasta",
    "compute_metadata",
    "write_metadata",
    "baselines_cache",
    "build_aggregate_summary",
    "build_precision_summary",
    "build_novel_subset_summary",
    # mars_index module (eager torch-free tier).
    "mars_index",
    "plot_triptych",
    "plot_apc_ablation",
    "plot_method_correlation",
    "plot_paired_scatter",
    "plot_pr_roc",
    "plot_precision_stratified",
    "plot_calibration",
    "plot_spearman_boxplot",
    "plot_precision_heatmap",
    "plot_meff_scatter",
    "compute_attention_couplings",
    "plot_attention_per_layer",
    # Accuracy vs MARS-distance scatter.
    "plot_accuracy_vs_similarity",
]
