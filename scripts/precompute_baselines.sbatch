#!/bin/bash
#SBATCH --job-name=nb-baselines
#SBATCH --account=<your-account>
#SBATCH --partition=<cpu-partition>
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4            # 4 MPI ranks per node
#SBATCH --cpus-per-task=12
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Precompute the MSA baselines (MI + pseudo-DCA) into the shared cache, so
# later GPU runs read them instead of recomputing this weight-independent
# stage. Families are distributed round-robin over MPI ranks; works across
# nodes as long as MSA_DIR and BASELINE_CACHE are on a shared filesystem.
#
# Prerequisite: filtered MSAs on disk (login node):
#   python scripts/run_pipeline.py --tier $TIER --download-only \
#       --msa-dir $RUNS_ROOT/msas/$TIER --verbose
#
# Submit:   sbatch scripts/precompute_baselines.sbatch
# Override: sbatch --export=ALL,TIER=medium,RUNS_ROOT=... scripts/precompute_baselines.sbatch

set -euo pipefail

TIER="${TIER:-medium}"
RUNS_ROOT="${RUNS_ROOT:-runs}"
MSA_DIR="${MSA_DIR:-${RUNS_ROOT}/msas/${TIER}}"
BASELINE_CACHE="${BASELINE_CACHE:-${RUNS_ROOT}/cache}"

# Activate your environment and MPI (adapt to your cluster), e.g.
#   module load OpenMPI
source "${VENV:-.venv}/bin/activate"

# BLAS threads per rank (used by np.linalg.inv in pseudo-DCA and the MI einsums).
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
mkdir -p logs

srun --cpus-per-task "${SLURM_CPUS_PER_TASK:-12}" python scripts/precompute_baselines.py \
    --tier "$TIER" \
    --output-dir "$MSA_DIR" \
    --baseline-cache "$BASELINE_CACHE" \
    --verbose
