#!/bin/bash
# Full pipeline, 5 seeds. Run from the package folder:  bash run_all.sh
# NT = threads per job (default 1). About 10-12 hours on 2 CPU cores; needs about 8 GB RAM.
set -e
cd "$(dirname "$0")/src"
LOG=../results/logs; mkdir -p $LOG
SEEDS="0 1 2 3 4"

python3 prep_unsw.py > $LOG/prep_unsw.out                                   # data/unsw.parquet

for ds in nsl unsw; do for sp in T R; do for s in $SEEDS; do               # Levels 1-2 and baselines
  python3 run_main.py $ds $sp $s > $LOG/main_${ds}_${sp}_${s}.out 2>&1
done; done; done
python3 latency.py > $LOG/latency.out 2>&1                                  # compute costs

for s in $SEEDS; do
  for ds in nsl unsw; do
    python3 drift.py $ds $s       > $LOG/drift_${ds}_${s}.out 2>&1          # Level 3: detectors and adaptation
    python3 adv.py $ds T $s       > $LOG/adv_${ds}_${s}.out 2>&1            # transfer attacks and noise
    python3 newexp.py $ds $s      > $LOG/newexp_${ds}_${s}.out 2>&1         # bounded escalation, calibration, rotation
    python3 full_system.py $ds $s > $LOG/full_${ds}_${s}.out 2>&1           # complete configuration
  done
  python3 prevention.py $s > $LOG/prevention_${s}.out 2>&1                  # UNSW-NB15 prevention replay
done

python3 stats.py > $LOG/stats.out                                           # results/summary.json
python3 make_results_summary.py                                             # results/RESULTS_SUMMARY.md
