"""End-to-end integration test: full pipeline from FASTA to visualizations."""
import numpy as np
import pytest

from nucleicbert.coevolution import (
    CouplingScorer,
    MSABaselines,
    score_msa,
    average_matrices,
    plot_heatmaps,
    plot_summary,
    spearman_r,
)


@pytest.mark.slow
def test_fasta_to_heatmaps(synthetic_msa_fasta, tiny_bert, tiny_tokenizer, tmp_path):
    """Full pipeline: FASTA → score_msa → average_matrices → plot_heatmaps.

    Exercises every layer of the coevolution module in a single call chain.
    """
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer)
    per_seq = score_msa(synthetic_msa_fasta, scorer)

    # average_matrices returns one [L, L] matrix per method
    avg = average_matrices(per_seq)
    assert set(avg.keys()) == {"logprob", "mutation", "jsd"}
    for method, mat in avg.items():
        assert isinstance(mat, np.ndarray), f"{method}: expected ndarray"
        assert mat.ndim == 2 and mat.shape[0] == mat.shape[1], f"{method}: expected square matrix"

    paths = plot_heatmaps(avg, str(tmp_path))
    pngs = [p for p in paths if p.suffix == ".png"]
    assert len(pngs) == 3
    assert all(p.exists() and p.stat().st_size > 0 for p in pngs)


@pytest.mark.slow
def test_mlm_vs_msa_comparison(synthetic_msa_fasta, tiny_bert, tiny_tokenizer):
    """MLM coupling matrices and MSA baseline matrices can be compared with spearman_r.

    Validates the cross-module comparison path without asserting specific values
    (the tiny_bert fixture is random, so correlation is not meaningful numerically).
    """
    scorer = CouplingScorer(tiny_bert, tiny_tokenizer)
    per_seq = score_msa(synthetic_msa_fasta, scorer)
    avg = average_matrices(per_seq)

    baselines = MSABaselines(synthetic_msa_fasta)
    mi = baselines.compute_mi()

    r = spearman_r(avg["logprob"], mi)
    assert isinstance(r, float)
    assert -1.0 <= r <= 1.0


@pytest.mark.slow
def test_summary_with_contacts(synthetic_msa_fasta, tiny_bert, tiny_tokenizer, tmp_path):
    """plot_summary with contacts writes precision@K rows to the CSV."""
    import csv

    scorer = CouplingScorer(tiny_bert, tiny_tokenizer)
    avg = average_matrices(score_msa(synthetic_msa_fasta, scorer))

    L = next(iter(avg.values())).shape[0]
    # Minimal summary_stats with correct schema
    methods = list(avg.keys())
    summary_stats = {
        m: {
            "mi": {"spearman_r": {"mean": 0.0, "std": 0.0}, "topk_overlap": {"mean": 0.0, "std": 0.0}},
            "dca": {"spearman_r": {"mean": 0.0, "std": 0.0}, "topk_overlap": {"mean": 0.0, "std": 0.0}},
        }
        for m in methods
    }
    contacts = np.array([[0, 1], [2, 3]], dtype=np.int64)
    paths = plot_summary(summary_stats, str(tmp_path), contacts=contacts, matrices=avg, k=2)

    csv_path = next(p for p in paths if p.suffix == ".csv")
    with csv_path.open("r") as fh:
        rows = list(csv.DictReader(fh))
    precision_rows = [r for r in rows if r["metric"] == "precision_at_k"]
    assert len(precision_rows) == len(methods)
    for row in precision_rows:
        assert 0.0 <= float(row["mean"]) <= 1.0
