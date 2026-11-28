#!/bin/bash
# Full Brain Treebank chain (2026-11-28), from spatialResolutionTesting/:
#   bash slurm/submit_full.sh <cache-build job id>
# 1 smoke_full (afterok cache build): 10 real runs at once
# 2 check_smoke_full (afterok 1): FAILS unless scripts/check_smoke_full.py passes
# 3 full_xsubj (1020 runs, 6 per task) + full_heldout (432 runs, 4 per task), afterok 2
# 4 reports fullxsubj / fullheld, afterany on their sweep
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/activate_env.sh
CACHE="$1"
ACC=(--account="$LOCEMB_ACCOUNT" --qos="$LOCEMB_QOS")
jid() { grep -oE '[0-9]+$' | tail -1; }
S=$(LOCEMB_PER_TASK=1 bash slurm/submit_sweep.sh configs/sweeps/smoke_full.yaml 10 --time=01:30:00 --dependency=afterok:"$CACHE" | jid)
C=$(sbatch --parsable "${ACC[@]}" --dependency=afterok:"$S" slurm/check_smoke_full.sbatch)
X=$(LOCEMB_PER_TASK=6 bash slurm/submit_sweep.sh configs/sweeps/full_xsubj.yaml 12 --time=03:30:00 --dependency=afterok:"$C" | jid)
H=$(LOCEMB_PER_TASK=4 bash slurm/submit_sweep.sh configs/sweeps/full_heldout.yaml 12 --time=03:00:00 --dependency=afterok:"$C" | jid)
RX=$(sbatch --parsable "${ACC[@]}" --dependency=afterany:"$X" slurm/main_report.sbatch fullxsubj)
RH=$(sbatch --parsable "${ACC[@]}" --dependency=afterany:"$H" slurm/main_report.sbatch fullheld)
echo "smoke=$S check=$C full_xsubj=$X full_heldout=$H report_xsubj=$RX report_held=$RH"
