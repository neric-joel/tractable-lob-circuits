#!/bin/bash
# Baseline experiment on one GPU. Account, QOS and partition are cluster specific and are
# passed on the command line, e.g.
#   sbatch -A <account> -q <qos> -p <partition> slurm/baseline.sbatch [extra experiment args]
#SBATCH --job-name=lobpc-baseline
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs

# Environment: LOBPC_ENV may point at a conda/mamba prefix; otherwise use the active Python.
if [[ -n "${LOBPC_ENV:-}" ]]; then
  module load mamba/latest 2>/dev/null || true
  source activate "$LOBPC_ENV"
fi

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python -m lobpc.experiment \
  --config "${CONFIG:-configs/baseline.yaml}" \
  --data-dir "${DATA_DIR:-data/raw}" \
  --out "${OUT_DIR:-runs/baseline-${SLURM_JOB_ID:-local}}" \
  "$@"

echo "end=$(date -Is)"
