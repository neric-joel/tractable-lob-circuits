#!/bin/bash
# Medium milestone (DSPN + PWN vs. DeepLOB / GRU) on one GPU. Account, QOS and partition are
# cluster specific and are passed on the command line, e.g.
#   sbatch -A <account> -q <qos> -p <partition> slurm/medium.sbatch [extra runner args]
#SBATCH --job-name=lobpc-medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
PY="${LOBPC_PYTHON:-python}"   # e.g. an env's bin/python, run with PYTHONPATH=src

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

PYTHONPATH=src "$PY" -m lobpc.medium \
  --config "${CONFIG:-configs/medium.yaml}" \
  --data-dir "${DATA_DIR:-data/raw}" \
  --out "${OUT_DIR:-runs/medium-${SLURM_JOB_ID:-local}}" \
  "$@"

echo "end=$(date -Is)"
