#!/usr/bin/env bash
# Seed + baseline runs for 2026-12-01 (launched as systemd user units so they survive session restarts)
set -u
ulimit -u 8192 2>/dev/null || true
cd /home/kyu/BigDB_Proj
export PYTHONPATH=$HOME/.cache/bigdb_extra OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false POLARS_MAX_THREADS=2
R=".venv/bin/python"
S=artifacts/deberta_v3_20261201_d4bffbd893b8
case "$1" in
  seed) CUDA_VISIBLE_DEVICES=0 exec $R experiments/deberta_train.py $S/seed_$2 --seed $2 ;;
  base) n=$(echo $2 | tr '/' '_'); [ -d artifacts/baselines_20261201/$n ] && { echo "skip: $n exists"; exit 0; }; CUDA_VISIBLE_DEVICES=1 exec $R experiments/deberta_train.py artifacts/baselines_20261201/$n --model $2 --seed 20261010 ;;
  score) for d in artifacts/deberta_v3_20261130 $S/seed_20261201 $S/seed_20261202; do [ -f $d/train_scores.npy ] || CUDA_VISIBLE_DEVICES=1 $R experiments/score_split.py $d/model train $d/train_scores.npy; done ;;
  context) CUDA_VISIBLE_DEVICES=$2 exec $R experiments/deberta_train.py artifacts/deberta_fix_20261201/context --context --max-len 192 --seed 20261010 ;;
  clean) CUDA_VISIBLE_DEVICES=$2 exec $R experiments/deberta_train.py artifacts/deberta_fix_20261201/noise_drop --drop artifacts/deberta_fix_20261201/noise_drop_idx.npy --seed 20261010 ;;
  ext) CUDA_VISIBLE_DEVICES=$2 exec $R experiments/eval_external.py $3 $4 ;;
  custom) g=$2; shift 2; CUDA_VISIBLE_DEVICES=$g exec $R experiments/deberta_train.py "$@" ;;
esac
