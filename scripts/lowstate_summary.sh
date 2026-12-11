#!/bin/sh
# Usage: scripts/lowstate_summary.sh
# Regenerates summary/lowstate_N16_j0.7.txt from the saved J2=0.7 states (CPU, about half an hour).
set -e
cd "$(dirname "$0")/.."
export JAX_PLATFORMS=cpu
P=.venv/bin/python
O=summary/lowstate_N16_j0.7.txt
: > $O
run() { echo "### $1" >> $O; shift; nice -n 10 $P experiments/lowstate_overlap.py --j2 0.7 "$@" 2>/dev/null >> $O; echo >> $O; }
run "from scratch, no projection, d32L4" --d-model 32 --n-layers 4 results/sfinal_J_N16_j0.7_r1_s*.npy results/sfinal_J_N16_j0.7_r0.1a100_s*.npy results/sfinal_J_N16_j0.7_budget_s*.npy results/sfinal_D_N16_j0.7_d32L4_*.npy
run "from scratch, no projection, d64L6" --d-model 64 --n-layers 6 results/sfinal_W_N16_j0.7_scratch_d64L6_*.npy results/sfinal_D_N16_j0.7_d64L6_*.npy
run "supervised fits and warm starts, d32L4" --d-model 32 --n-layers 4 results/sfit_F_N16_j0.7_d32L4_s*.npy results/sfinal_W_N16_j0.7_warm_d32L4_s*.npy
run "supervised fits and warm starts, d64L6" --d-model 64 --n-layers 6 results/sfit_F_N16_j0.7_d64L6_s*.npy results/sfinal_W_N16_j0.7_warm_d64L6_s*.npy results/sfinal_V_N16_j0.7_warm_d64L6_*.npy
run "translation projection chi=-1, 2 translations, d32L4" --d-model 32 --n-layers 4 --trans-sym -1 --trans-n 2 results/sfinal_T_N16_j0.7_d32L4_tm_s*.npy
run "translation projection chi=+1, 2 translations, d32L4" --d-model 32 --n-layers 4 --trans-sym 1 --trans-n 2 results/sfinal_T_N16_j0.7_d32L4_tp_s*.npy
run "translation projection chi=-1, 4 translations, d32L4" --d-model 32 --n-layers 4 --trans-sym -1 --trans-n 4 results/sfinal_T_N16_j0.7_d32L4_tm4_s*.npy
run "translation projection chi=-1, 8 translations, d32L4" --d-model 32 --n-layers 4 --trans-sym -1 --trans-n 8 results/sfinal_T_N16_j0.7_d32L4_tm8_s*.npy
run "translation projection chi=-1, 16 translations, d32L4" --d-model 32 --n-layers 4 --trans-sym -1 --trans-n 16 results/sfinal_T_N16_j0.7_d32L4_tmfull_s*.npy results/sfinal_T_N16_j0.7_d32L4_tmfull_r1_s*.npy
run "translation projection chi=-1, 2 translations, d64L6" --d-model 64 --n-layers 6 --trans-sym -1 --trans-n 2 results/sfinal_T_N16_j0.7_d64L6_tm_*.npy
echo done
