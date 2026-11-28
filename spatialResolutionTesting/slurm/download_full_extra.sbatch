#!/bin/bash
# Full Brain Treebank, the 5 extra recordings our designs use (2026-11-28):
#   person 6 trials 1 + 4 (two movies: joins the held-out-shaft test, 7 people)
#   people 5, 8, 9 trial 0 (one movie each: join the new-person test, 10 people)
# ~16 GB zipped. Only these files are fetched (the Neuroprobe script would re-fetch all).
#SBATCH --job-name=btb-download-extra
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source slurm/activate_env.sh
ROOT="${ROOT_DIR_BRAINTREEBANK%/}"
mkdir -p "$ROOT/../braintreebank_zip"
for f in sub_5_trial000 sub_6_trial001 sub_6_trial004 sub_8_trial000 sub_9_trial000; do
  [ -f "$ROOT/$f.h5" ] && { echo "have $f"; continue; }
  z="$ROOT/../braintreebank_zip/$f.h5.zip"
  sub="${f%_trial*}"; tr="${f#*_trial}"; tr="trial${tr}"
  curl -fsSL --retry 5 -C - -o "$z" "https://braintreebank.dev/data/subject_data/$sub/$tr/$f.h5.zip"
  python -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$z" "$ROOT"
  rm -f "$z"
  [ -f "$ROOT/$f.h5" ] && echo "OK $f" || { echo "MISSING $f after extract"; ls "$ROOT" | grep "$f"; exit 1; }
done
echo "All 5 extra recordings present"
