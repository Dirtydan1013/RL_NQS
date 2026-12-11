#!/bin/bash
# Usage: scripts/submit.sh <job-name> <python script and args...>
# Submits one single-GPU job to gpunode02; stdout/stderr go to logs/<job-name>.log
set -euo pipefail
name=$1; shift
cd "$(dirname "$0")/.."
sbatch --parsable -p gpu -w gpunode02 --gres=gpu:1 -c 6 --mem=32G -t 12:00:00 \
  -J "$name" -o "logs/$name.log" \
  --wrap "XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python $*"
