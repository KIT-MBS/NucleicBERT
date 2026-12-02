#!/bin/bash
#SBATCH --job-name=nb-coevolution-mpi
#SBATCH --account=<your-account>
#SBATCH --partition=<gpu-partition>
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4            # 4 MPI ranks per node, 1 GPU each
#SBATCH --cpus-per-task=12             # 48 CPUs / 4 ranks per node
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Multi-node MPI run of the coevolution pipeline. Families are distributed
# round-robin over MPI ranks; each rank uses a single GPU, and rank 0 also
# writes the tier-level aggregate. Use this instead of run_pipeline.sbatch
# when single-node wall time is the constraint (typically with
# --include-epistasis). Under MPI --num-gpus must be 1: the intra-node
# torch.multiprocessing path and multi-rank MPI are mutually exclusive.
#
# Requires mpi4py built against the cluster's MPI (pip install -e '.[mpi]'
# after loading the MPI module).
#
# Same directory layout and login-node download step as run_pipeline.sbatch.
#
# Submit:   CHECKPOINT=/path/to/pretrained.pt sbatch scripts/run_pipeline_mpi.sbatch
# Override: sbatch --export=ALL,TIER=medium,INCLUDE_EPISTASIS=1,CHECKPOINT=... scripts/run_pipeline_mpi.sbatch
# Scale:    change --nodes to change the rank count.

set -euo pipefail

: "${CHECKPOINT:?Set CHECKPOINT to the pretrained NucleicBERT weights (see docs/README.md)}"
TIER="${TIER:-medium}"
RUNS_ROOT="${RUNS_ROOT:-runs}"
MSA_DIR="${MSA_DIR:-${RUNS_ROOT}/msas/${TIER}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/pretrained-${TIER}-mpi-$(date +%Y%m%d-%H%M%S)}"
BASELINE_CACHE="${BASELINE_CACHE:-${RUNS_ROOT}/cache}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MAX_SEQUENCES="${MAX_SEQUENCES:-200}"
MARS_INDEX="${MARS_INDEX:-}"            # optional: mars_index.npz from scripts/build_mars_index.py
NOVEL_THRESHOLD="${NOVEL_THRESHOLD:-0.3}"
INCLUDE_EPISTASIS="${INCLUDE_EPISTASIS:-0}"
SAVE_PER_SEQ_MATRICES="${SAVE_PER_SEQ_MATRICES:-0}"
METHODS="${METHODS:-logprob jsd}"       # see run_pipeline.sbatch
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-1}"

# Activate your environment and MPI (adapt to your cluster), e.g.
#   module load OpenMPI
source "${VENV:-.venv}/bin/activate"

# BLAS threads per rank. SLURM sets CUDA_VISIBLE_DEVICES per rank when
# --gres=gpu:4 and --ntasks-per-node=4 are used; do not export it here.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
mkdir -p "$OUTPUT_DIR" logs

EXTRA_FLAGS=()
[[ -n "$MARS_INDEX" ]] && EXTRA_FLAGS+=(--mars-index "$MARS_INDEX" --novel-threshold "$NOVEL_THRESHOLD")
[[ "$INCLUDE_EPISTASIS" == "1" ]] && EXTRA_FLAGS+=(--include-epistasis)
[[ "$SAVE_PER_SEQ_MATRICES" == "1" ]] && EXTRA_FLAGS+=(--save-per-seq-matrices)
[[ "$SKIP_DOWNLOAD" == "1" ]] && EXTRA_FLAGS+=(--skip-download)

srun --cpus-per-task "${SLURM_CPUS_PER_TASK:-12}" python scripts/run_pipeline.py \
    --tier "$TIER" \
    --checkpoint "$CHECKPOINT" \
    --num-gpus 1 \
    --batch-size "$BATCH_SIZE" \
    --max-sequences "$MAX_SEQUENCES" \
    --baseline-cache "$BASELINE_CACHE" \
    --msa-dir "$MSA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --methods $METHODS \
    --tf32 \
    --verbose \
    "${EXTRA_FLAGS[@]}"
