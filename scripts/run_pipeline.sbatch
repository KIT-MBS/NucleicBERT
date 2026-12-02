#!/bin/bash
#SBATCH --job-name=nb-coevolution
#SBATCH --account=<your-account>
#SBATCH --partition=<gpu-partition>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1            # one task; it spawns NUM_GPUS workers internally
#SBATCH --cpus-per-task=48             # whole-node CPUs feed the spawned workers
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Single-node coevolution analysis for one tier, sharding the MLM scoring
# over NUM_GPUS GPUs via torch.multiprocessing.
#
# Directory layout (expected by scripts/aggregate_cross_family_metrics.py):
#   $RUNS_ROOT/msas/<tier>/<family>/       filtered MSAs, metadata, contacts
#   $RUNS_ROOT/cache/<family>/             MI / pseudo-DCA baseline cache
#   $RUNS_ROOT/pretrained-<tier>-<time>/   per-run results
#
# Many HPC compute nodes have no internet access. Download the Rfam
# alignments once on a login node first:
#   python scripts/run_pipeline.py --tier $TIER --download-only \
#       --msa-dir $RUNS_ROOT/msas/$TIER --verbose
#
# Submit:   CHECKPOINT=/path/to/pretrained.pt sbatch scripts/run_pipeline.sbatch
# Override: sbatch --export=ALL,TIER=medium,CHECKPOINT=...,RUNS_ROOT=... scripts/run_pipeline.sbatch
# Tiers:    small | medium | large | low_meff (see data/manifests/)

set -euo pipefail

: "${CHECKPOINT:?Set CHECKPOINT to the pretrained NucleicBERT weights (see docs/README.md)}"
TIER="${TIER:-small}"
RUNS_ROOT="${RUNS_ROOT:-runs}"
MSA_DIR="${MSA_DIR:-${RUNS_ROOT}/msas/${TIER}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/pretrained-${TIER}-$(date +%Y%m%d-%H%M%S)}"
BASELINE_CACHE="${BASELINE_CACHE:-${RUNS_ROOT}/cache}"
NUM_GPUS="${NUM_GPUS:-4}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MAX_SEQUENCES="${MAX_SEQUENCES:-200}"
MARS_INDEX="${MARS_INDEX:-}"            # optional: mars_index.npz from scripts/build_mars_index.py
NOVEL_THRESHOLD="${NOVEL_THRESHOLD:-0.3}"
INCLUDE_EPISTASIS="${INCLUDE_EPISTASIS:-0}"          # 1 adds the epistasis method (~30-60x slower)
SAVE_PER_SEQ_MATRICES="${SAVE_PER_SEQ_MATRICES:-0}"  # 1 also writes per_seq_couplings.npz per family
# MLM methods. "logprob jsd" skips the ~3*L^2 substitution sweep of 'mutation'
# (~4x faster); JSD is nearly free because it reuses logprob's double-masked
# [L, L, V] tensor. Use "logprob mutation jsd" to enable the per-sequence
# mean-rank ensemble, which needs all three methods.
METHODS="${METHODS:-logprob jsd}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-1}"      # set to 0 only if compute nodes have internet

# Activate your environment (adapt to your cluster, e.g. module loads).
source "${VENV:-.venv}/bin/activate"

# BLAS threads per spawned worker.
export OMP_NUM_THREADS="$(( ${SLURM_CPUS_PER_TASK:-48} / NUM_GPUS ))"
mkdir -p "$OUTPUT_DIR" logs

EXTRA_FLAGS=()
[[ -n "$MARS_INDEX" ]] && EXTRA_FLAGS+=(--mars-index "$MARS_INDEX" --novel-threshold "$NOVEL_THRESHOLD")
[[ "$INCLUDE_EPISTASIS" == "1" ]] && EXTRA_FLAGS+=(--include-epistasis)
[[ "$SAVE_PER_SEQ_MATRICES" == "1" ]] && EXTRA_FLAGS+=(--save-per-seq-matrices)
[[ "$SKIP_DOWNLOAD" == "1" ]] && EXTRA_FLAGS+=(--skip-download)

srun --cpus-per-task "${SLURM_CPUS_PER_TASK:-48}" python scripts/run_pipeline.py \
    --tier "$TIER" \
    --checkpoint "$CHECKPOINT" \
    --num-gpus "$NUM_GPUS" \
    --batch-size "$BATCH_SIZE" \
    --max-sequences "$MAX_SEQUENCES" \
    --baseline-cache "$BASELINE_CACHE" \
    --msa-dir "$MSA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --methods $METHODS \
    --tf32 \
    --verbose \
    "${EXTRA_FLAGS[@]}"
