#!/usr/bin/env bash
# Run remaining jobs one at a time, only while the user@ service task count leaves headroom (limit 500, shared with Orca).
cd /home/kyu/BigDB_Proj
PIDS=/sys/fs/cgroup/user.slice/user-1015.slice/user@1015.service/pids.current
wait_room() { until [ "$(cat $PIDS)" -lt "$1" ]; do sleep 30; done; }
wait_room 420; experiments/run_seed_baseline.sh context 1 > artifacts/deberta_fix_20261201/context.log 2>&1
wait_room 420; experiments/run_seed_baseline.sh base beomi/kcbert-base > artifacts/baselines_20261201/beomi_kcbert-base.log 2>&1
