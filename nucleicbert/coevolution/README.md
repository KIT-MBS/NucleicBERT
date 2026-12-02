# Coevolution analysis (`nucleicbert.coevolution`)

Pairwise coupling scores derived from the NucleicBERT masked-language model,
compared against classical MSA coevolution baselines (mutual information and
mean-field pseudo-DCA) and against known secondary-structure contacts from
Rfam.

For each Rfam family, the pipeline

1. downloads the Rfam alignment, converts and filters it, and extracts the
   known contacts from the `SS_cons` annotation;
2. scores every sequence of the alignment with the language model and maps the
   per-sequence coupling matrices back onto alignment columns;
3. averages them and applies the average product correction (APC);
4. computes the MI and pseudo-DCA baselines on the same alignment;
5. compares all methods with each other and with the known contacts
   (Spearman correlation, top-K overlap, precision@K, PR/ROC, calibration, ...)
   and writes plots, CSV tables and a `visualization_summary.json`.

Tier-level results can then be aggregated across families
(`scripts/aggregate_cross_family_metrics.py`).

## Coupling methods

| Method | Score for the pair (*i*, *j*) |
|---|---|
| `logprob` | Drop in log-probability of the true nucleotide at the masked position *i* when *j* is masked as well. |
| `mutation` | Mean shift of that log-probability when *j* is substituted by each alternative nucleotide. |
| `jsd` | Jensen–Shannon divergence between the predicted distributions at *i* with and without *j* masked. It reuses the `logprob` forward passes, so it is nearly free. |
| `epistasis` | Non-additive effect of double substitutions at *i* and *j*. Costs `O(L² · \|A\|²)` per sequence and is off by default (`--include-epistasis`). |
| `mi` | Mutual information with pseudocounts and sequence reweighting, APC applied. |
| `dca` | Mean-field pseudo-DCA (Morcos et al. 2011). |

All MLM matrices are symmetrised. When `logprob`, `mutation` and `jsd` are all
computed, a per-sequence mean-rank `ensemble` of the three is reported as well.

## Installation

```bash
pip install -e .            # core
pip install -e '.[mpi]'     # optional: multi-node runs via mpi4py
pip install -e '.[test]'    # optional: test suite
```

The coevolution code was tested with Python 3.12.

The pretrained NucleicBERT weights are available on
[Zenodo](https://doi.org/10.5281/zenodo.16989562). Pass the path to the
pretrained checkpoint (Lightning `.ckpt` or plain state dict) via
`--checkpoint`.

For multi-node runs, build `mpi4py` against your cluster's MPI: load the MPI
module before `pip install -e '.[mpi]'`, and check the link target with
`python -c "from mpi4py import MPI; print(MPI.Get_library_version())"`.

## Family sets (tiers)

Families are defined in [`data/manifests/`](../../data/manifests/):

| Tier | Families | Purpose |
|---|---|---|
| `small` | 1 | Smoke test (tRNA, RF00005) |
| `medium` | 7 | Main benchmark |
| `large` | 6 | Main benchmark, long alignments |
| `low_meff` | 7 | Families with few effective sequences |

Each entry names the Rfam accession, which alignment to use (`seed`/`full`)
and the filter settings (`min_seqs`, `max_gap_frac`, `max_sequences`).

## Running the pipeline

The download stage only needs `numpy` (torch is never imported), so it can run
on an HPC login node with internet access; the analysis stage can then run on
compute nodes without it.

```bash
# 1. Download, convert and filter the alignments of a tier.
python scripts/run_pipeline.py --tier medium --download-only \
    --msa-dir runs/msas/medium --verbose

# 2. Analyse (single GPU).
python scripts/run_pipeline.py --tier medium --skip-download \
    --msa-dir runs/msas/medium \
    --output-dir runs/pretrained-medium \
    --baseline-cache runs/cache \
    --checkpoint path/to/pretrained.pt \
    --device cuda --verbose

# Same, one family only:
python scripts/run_pipeline.py --tier medium --accession RF00050 ...

# List the families of a tier and a rough runtime estimate:
python scripts/run_pipeline.py --tier medium --dry-run
```

Useful options (see `--help` for all):

| Option | Effect |
|---|---|
| `--methods logprob mutation jsd` | MLM methods to compute. Default `logprob jsd`; all three are needed for the ensemble. |
| `--include-epistasis` | Add the (expensive) epistasis method. |
| `--num-gpus N` | Shard the per-sequence scoring over `N` GPUs on one node (mutually exclusive with `--device`). |
| `--batch-size B` | Per-device batch size (default 32). |
| `--tf32` / `--no-tf32` | TF32 matmuls in multi-GPU workers (default on, ~5–8× faster on A100/H100). `--no-tf32` gives results bit-identical to the single-device path. |
| `--min-sep S` | Minimum sequence separation \|*i*−*j*\| for the headline metrics (default 6). |
| `--top-k K` | Top-K size (default `min(L_eff, n_pairs)` per matrix). |
| `--baseline-cache DIR` | Shared cache for the MI/DCA baselines (see below). |
| `--mars-index PATH` | Relate accuracy to the similarity of each sequence to the pretraining data (see below). |
| `--save-per-seq-matrices` | Also store all per-sequence coupling matrices (`per_seq_couplings.npz`). |
| `--shuffle-columns`, `--null-seed` | Null control on a column-shuffled alignment. |

### Other entry points

* `scripts/run_msa_visualization.py --msa aln.fasta --checkpoint ... [--contacts contacts.tsv]`
  runs the analysis on a single aligned FASTA you already have. It takes the
  same `--methods`, `--num-gpus` and cache options and additionally offers
  `--attention-analysis` (couplings read from the attention maps of every
  layer and head) and `--apc-ablation-method`.
* `scripts/run_pairwise_analysis.py --method all --checkpoint ... --sequence ACGU... [--msa aln.fasta]`
  scores a single sequence and writes the matrices as `.npy`.
* `scripts/precompute_baselines.py` fills the baseline cache on CPU nodes
  ahead of the GPU runs (MPI-parallel over families).

### HPC (SLURM) templates

[`scripts/`](../../scripts/) contains SLURM templates. Set your account and
partition, and adapt the environment activation to your cluster.

| Script | Layout |
|---|---|
| `run_pipeline.sbatch` | 1 node, `NUM_GPUS` GPUs, families processed one after another. |
| `run_pipeline_mpi.sbatch` | Several nodes, one MPI rank per GPU, families distributed over ranks. |
| `precompute_baselines.sbatch` | CPU-only MPI job that fills the baseline cache. |

All three use the directory layout below, which is also what the aggregation
script expects:

```
$RUNS_ROOT/
├── msas/<tier>/<family>/         # downloaded + filtered alignments, metadata.json, contacts.tsv
├── cache/<family>/baselines.npz  # MI / pseudo-DCA cache
└── pretrained-<tier>-<time>/     # one directory per analysis run
    ├── <family>/                 # per-family results
    └── _aggregate/               # tier-level summary
```

```bash
CHECKPOINT=/path/to/pretrained.pt TIER=medium RUNS_ROOT=$SCRATCH/nucleicbert \
    sbatch scripts/run_pipeline.sbatch
```

Under MPI, `--num-gpus` must be 1. Multi-GPU sharding within a rank and
multi-rank MPI cannot be combined.

## Outputs

Per family (`<output-dir>/<family>/`):

* `<method>.png`: averaged, APC-corrected coupling map for each method, with known contacts overlaid.
* `triptych_<method>.png`: the MLM map next to the MI and DCA maps.
* `spearman_r.png`, `topk_overlap.png`, `summary.png`: per-sequence agreement with the baselines.
* `pr_roc.png`, `precision_stratified.png`, `calibration.png`: accuracy against the known contacts, overall and by sequence separation.
* `method_correlation.png`, `paired_scatter.png`, `apc_ablation_<method>.png`: method comparisons.
* `training_similarity.csv`, `accuracy_vs_similarity.png`: only with `--mars-index`.
* `visualization_summary.json`: all headline metrics.
* Each plot comes with a `.csv` holding its data and a `_meta.json` describing it.

Per tier (`<output-dir>/_aggregate/`): `summary.csv` (long format, one row per
family × method × baseline × metric), `precision.csv`, cross-family plots
(`spearman_boxplot.png`, `precision_heatmap.png`, `meff_scatter.png`) and,
with `--mars-index`, `novel_subset_metrics.csv`.

## Cross-family aggregation and figures

```bash
# Top-L / Top-2L / AUPRC / enrichment for every family of every run under RUNS_ROOT,
# against three references (known contacts, top-L DCA pairs, top-L MI pairs).
python scripts/aggregate_cross_family_metrics.py --runs-root $RUNS_ROOT [--also-png]

# Re-render the per-family plots from the stored CSV/NPZ files (no model needed).
python scripts/replot_family.py --runs-root $RUNS_ROOT [--family RF00050]

# Panels (b) and (c) of the coevolution figure in the paper.
python scripts/replot_paper_coevolution_figure.py \
    --src-dir $RUNS_ROOT/_aggregate_cross_family/true_contacts --out-dir figs/
```

## Similarity to the pretraining data (MARS)

To test whether the model's accuracy depends on how close a sequence is to the
pretraining data, build a k-mer (k = 15) Jaccard index of the MARS pretraining
corpus once and pass it to the pipeline:

```bash
python scripts/build_mars_index.py --mars-corpus path/to/mars_txt_shards/ --output mars_index.npz
python scripts/run_pipeline.py ... --mars-index mars_index.npz [--novel-threshold 0.3]
```

Building the index for the full corpus (~22 M sequences) needs 12–18 GB of
RAM; `--max-sequences` builds it from a subset.

## Baseline cache

MI and pseudo-DCA do not depend on the model weights. They are cached per
family in `baselines.npz`, keyed by a SHA-256 hash of the alignment bytes and
all baseline parameters (pseudocount, gap strategy, reweighting and gap-filter
thresholds). Moving the alignment does not invalidate the cache; changing its
content does. If the cached parameters do not match the requested ones, the
run stops with an error instead of silently recomputing. `--force-recompute`
overwrites the cache, and `--no-cache` bypasses it.

MI matrices are bit-identical for any number of MPI ranks or BLAS threads.
DCA matrices agree to about 1e-12 (absolute), because the matrix inversion
depends on the BLAS thread count.

## Python API

```python
from transformers import PreTrainedTokenizerFast
from nucleicbert.models.bert import BERT, NB_CONFIG
from nucleicbert.coevolution import CouplingScorer, MSABaselines, apply_apc
from nucleicbert.coevolution._checkpoint import load_state_dict_from_checkpoint

model = BERT(**NB_CONFIG)
model.load_state_dict(load_state_dict_from_checkpoint("pretrained.pt", map_location="cuda"))
model.to("cuda").eval()
tokenizer = PreTrainedTokenizerFast(tokenizer_file="nucleicbert/tokenizers/noncoding_seqs.json")

scorer = CouplingScorer(model, tokenizer, device="cuda")
M = apply_apc(scorer.compute_logprob_influence("GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACA"))

baselines = MSABaselines("alignment.filtered.fasta")
mi = baselines.compute_mi()           # APC already applied
dca = baselines.compute_pseudo_dca()  # no APC
```

The per-family analysis is `nucleicbert.coevolution.pipeline.analyze_family`.
It is not re-exported from the package, so that importing
`nucleicbert.coevolution` stays torch-free for the download stage.

Conventions: all L×L comparisons use the upper triangle (`i < j`). MI is
APC-corrected inside `compute_mi`, DCA is used raw, and MLM matrices are
APC-corrected after averaging. Gap positions are NaN in per-sequence matrices
and are ignored when averaging.

## Tests

```bash
pip install -e '.[test]'
pytest                 # fast tests
pytest -m ""           # including slow tests
```

GPU tests run only with at least two CUDA devices. MPI tests need `mpi4py` and
`mpiexec`.
