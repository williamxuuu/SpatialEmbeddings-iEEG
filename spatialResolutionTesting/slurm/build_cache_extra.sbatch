#!/bin/bash
# Filter the 5 extra full-Brain-Treebank recordings into the session cache (CPU).
#   sbatch --dependency=afterok:<download job> slurm/build_cache_extra.sbatch
#SBATCH --job-name=btb-cache-extra
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source slurm/activate_env.sh
P=(5:0 6:1 6:4 8:0 9:0)
python scripts/build_session_cache.py --config configs/neuroprobe.yaml --pairs "${P[$SLURM_ARRAY_TASK_ID]}"
