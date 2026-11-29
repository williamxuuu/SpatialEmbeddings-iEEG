# spatialResolutionTesting

Shared code for both experiments, plus Experiment 1 (how detailed should location be?). Experiment 2's sweeps, docs, and report live in [`../softRegionTesting`](../softRegionTesting) and run through this folder's code and Slurm scripts. Run every command below from this folder.

How should intracranial EEG (sEEG/iEEG) models be told **where each electrode is**?

- **Experiment 1:** how detailed should that location be? Resolution vs. performance, per model and per preprocessing setup.
- **Experiment 2:** should an electrode near a border get a **weighted mix of nearby regions** instead of exactly one region?

**Start here:** [`docs/pilot.md`](docs/pilot.md), the first real-data run and its go/no-go rules. Experiment 2's pilot: [`../softRegionTesting/README.md`](../softRegionTesting/README.md).
The full plan, feasibility, and compute estimates are in [`docs/experiments.md`](docs/experiments.md). New to Slurm? Read [`docs/slurm_guide.md`](docs/slurm_guide.md).

## Layout

```
configs/
  base.yaml                 defaults for every run
  smoke.yaml                tiny synthetic run (laptop / first cluster test)
  neuroprobe.yaml           real data (Neuroprobe / Brain Treebank)
  sweeps/                   Experiment 1 grids -> one Slurm array each (Experiment 2's are in ../softRegionTesting)
src/locemb/
  data/                     synthetic data, Neuroprobe adapter, preprocessing, whole-recording filter cache
  spatial/atlases.py        atlases & cube grids: MNI point -> region
  spatial/assign.py         electrode -> region weights (hard / sphere / gaussian / prob / trilinear, controls)
  spatial/encodings.py      none / region-weighted / xyz-coordinate encoders
  models/                   small population transformer + region-pooled linear baseline
  train.py                  one run: train, early-stop, test, write metrics.json
  sweep.py                  sweep YAML -> runs/<exp>.jsonl (one line per run)
slurm/                      env setup, sbatch scripts, submit_sweep.sh, cluster.env.example
scripts/                    inspect Neuroprobe, build filter cache, pilot report, collect results, plot, estimate compute
tests/                      pytest (spatial logic + end-to-end tiny runs)
```

## Quick start (laptop)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                                        # ~10 s
python -m locemb.train --config configs/smoke.yaml spatial.type=region spatial.atlas=grid40
```

Any config value can be overridden on the command line as `key.subkey=value`.

## On the cluster

```bash
cp slurm/cluster.env.example slurm/cluster.env    # fill in account/QOS/paths
bash slurm/setup_env.sh                           # once, on a login node
bash slurm/submit_sweep.sh configs/sweeps/smoke.yaml 4
python scripts/collect_results.py results/smoke_sweep --sweep runs/smoke_sweep.jsonl
```

Then do the same with `configs/sweeps/exp1_resolution.yaml`, and `bash ../softRegionTesting/submit.sh exp2_soft_regions` for Experiment 2. Plot with:

```bash
python scripts/plot_results.py results/exp1_resolution --kind curve
python scripts/plot_results.py ../softRegionTesting/results/exp2_soft_regions --kind dots
```

## Results

The findings and links to every report are in the [top-level README](../README.md). Reports are in [`reports/`](reports/). Each is written by `scripts/main_report.py` from `results/` and follows the analysis fixed in the matching sweep header.

## Main protocol (as run)

- **Data:** Brain Treebank via Neuroprobe, `speech` task, every usable contact (`data.electrodes: all`).
  - Lite recordings by default.
  - `data.recordings` adds any other recording, with Lite-style windows (balanced random cap of 3500 per recording).
- **Recipe:** STFT front end, session z-scoring, CLS readout (`configs/neuroprobe_v2.yaml`, chosen in Phase 0).
  - CAR reference, except held-out shafts, which use the shaft Laplacian: it never mixes a hidden shaft into a training channel.
- **Splits** (`data.split`):

  | Split | What it does |
  |---|---|
  | `cross_session` | Train on one movie, test on the other. |
  | `cross_subject` | Leave one person out. Fixed 20 epochs, last epoch. `train.calibrate` adds the frozen-model readout refit. |
  | `heldout_shafts` | Whole shafts hidden. Model selection uses the training shafts; the test uses the hidden shafts only. |

- **Statistics:** seed (and split) means per person, then an exact sign-flip test across people.
- **Cluster:** submit chains with `slurm/submit_*.sh`. Each one is: concurrent smoke test → gate script → sweeps → reports.

## Status / known gaps

- **Done:** every experiment in the top-level README on Neuroprobe Lite (6 people). Full Brain Treebank (10 / 7 people) is running (`slurm/submit_full.sh`).
- **One task so far** (speech vs. non-speech). Other Neuroprobe tasks are untested.
- **The model is a stand-in:** a small BaRISTA/PopT-style transformer trained from scratch. To ask whether the best resolution depends on architecture, wrap real models behind `build_model` in `src/locemb/models/__init__.py`.
- **People 5, 8 and 9 have one movie each,** so they can't take part in train-on-one-movie tests (cross-session, held-out shafts).
- **Lobe grouping is approximate:** keyword rules over Harvard-Oxford labels (`spatial/atlases.py`).
