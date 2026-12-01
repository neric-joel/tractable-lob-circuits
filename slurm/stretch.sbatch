#!/bin/bash
# Stretch milestone studies on one GPU. Account, QOS and partition are cluster specific:
#   STUDY=online sbatch -A <account> -q <qos> -p <partition> slurm/stretch.sbatch [extra runner args]
# STUDY is one of online | completion | scaling.
#SBATCH --job-name=lobpc-stretch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
PY="${LOBPC_PYTHON:-python}"   # e.g. an env's bin/python, run with PYTHONPATH=src
STUDY="${STUDY:-online}"
# torch.compile needs a C/C++ compiler; load one if the cluster provides modules
if [ -n "${COMPILER_MODULE:-}" ]; then module load "$COMPILER_MODULE" || true; fi

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} study=$STUDY start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

PYTHONPATH=src "$PY" -m lobpc.stretch "$STUDY" \
  --config "${CONFIG:-configs/stretch.yaml}" \
  --data-dir "${DATA_DIR:-data/raw}" \
  --out "${OUT_DIR:-runs/$STUDY-${SLURM_JOB_ID:-local}}" \
  "$@"

echo "end=$(date -Is)"
