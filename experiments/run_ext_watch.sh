#!/usr/bin/env bash
# Score each run on APEACH/challenge as soon as its metrics.json appears (GPU 1, one at a time).
cd /home/kyu/BigDB_Proj
S=artifacts/deberta_v3_20261201_d4bffbd893b8
declare -A RUNS=([a2_context]=artifacts/deberta_fix_20261201/context [kc_ctx_s20261010]=artifacts/kcelectra_20261201/ctx_s20261010
 [kc_ctxdrop_s20261010]=artifacts/kcelectra_20261201/ctxdrop_s20261010 [kc_ctxdrop_s20261201]=artifacts/kcelectra_20261201/ctxdrop_s20261201
 [kc_ctxdrop_s20261202]=artifacts/kcelectra_20261201/ctxdrop_s20261202)
while :; do
  left=0
  for k in "${!RUNS[@]}"; do
    [ -f reports/seed_baseline_20261201/ext/$k.json ] && continue; left=1
    [ -f ${RUNS[$k]}/metrics.json ] && experiments/run_seed_baseline.sh ext 1 ${RUNS[$k]} $k
  done
  [ $left = 0 ] && break; sleep 60
done
