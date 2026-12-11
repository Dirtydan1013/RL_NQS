#!/bin/bash
# Usage: scripts/submit_many.sh <job-name> <parallelism> <cmdfile>
# cmdfile: one run per line, "<tag> <python script and args...>"; each run logs to logs/<tag>.log.
# All runs share one GPU of gpunode02 (they are small), <parallelism> at a time.
set -euo pipefail
name=$1; par=$2; cmds=$(realpath "$3")
cd "$(dirname "$0")/.."
sbatch --parsable -p gpu -w gpunode02 --gres=gpu:1 -c 12 --mem=48G -t 12:00:00 \
  -J "$name" -o "logs/$name.batch.log" --wrap "
export XLA_PYTHON_CLIENT_PREALLOCATE=false
xargs -P $par -L 1 sh -c 'tag=\$0; .venv/bin/python \"\$@\" > logs/\$tag.log 2>&1' < $cmds"
