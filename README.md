# SpatialEmbeddings-iEEG

How should an intracranial EEG (sEEG) model be told **where each electrode is**, and **how fine should that location be**? We train a small population transformer from scratch on Brain Treebank (Neuroprobe benchmark, speech vs. non-speech) and compare location codes: none, cubes of 80 / 40 / 20 / 10 / 5 mm, anatomical atlases (Schaefer 400 / 1000, Destrieux), soft (Gaussian-weighted) vs. hard region assignment, per-electrode IDs, and shuffled-location controls.

The question is a mechanism question. Is there a best location resolution, and does it move with how much data shares each region?

> **Status (2026-11-28).** All results below are on Neuroprobe Lite (**6 people**). A replication on full Brain Treebank (**10 people** for new-person tests, **7** for held-out shafts, plus Destrieux) is running. With 6 people the smallest possible p-value of the exact sign-flip test across people is 0.031. No correction for multiple tests has been applied, so treat single p = 0.031 results as suggestive.

## Main findings so far

| # | Finding | Strength |
|---|---|---|
| 1 | **Within a person, location codes act mostly as electrode name tags.** Finer is always better (best at 5 mm, about equal to per-electrode IDs), so there is no interior optimum. True location still adds something: 20 mm cubes beat shuffled cubes by **+0.04 AUC** at every data level (5–6/6 people). | Solid |
| 2 | **Location transfers to new people once the readout is calibrated.** With the model frozen and only a linear readout refit on ~13 min of the new person, 20 mm cubes gain **+0.085 AUC** over no location (6/6 people, p = 0.031). Soft Schaefer gains **+0.114** (6/6). Zero-shot, the gain is inconsistent (3/6). | Solid |
| 3 | **There is a best cube size for new people, near 20 mm.** It beats 80, 40, 10 and 5 mm at every calibration level. It is not clear at 30% electrode density. | Suggestive |
| 4 | **On never-trained electrodes (held-out shafts), the best size moves finer with more data:** ~36 mm with 25% of training shafts, ~15 mm at 50%, ~11 mm at 100% (+0.84 octaves per doubling, bootstrap P(> 0) = 0.95; interaction permutation p = 0.009, but 3/6 people). | Suggestive |
| 5 | **Coverage is the mechanism.** Fine codes lose because a new contact's region often had no training electrodes ("unknown"). Adding coverage to the curve fit removes the optimum. Soft regions help by cutting unknown weight (Schaefer 1000: 39% → 17%), so soft helps when coverage is poor and stops helping or hurts when it is good. | Consistent across 3 experiments |
| 6 | **Anatomical atlases transfer better than cubes to unseen electrodes**: on hidden shafts, Schaefer 400 scores 0.605 vs. at most 0.55 for cubes at similar coverage, and swapping its codes costs **0.07–0.08 AUC** (6/6 people). | Solid (one atlas) |
| 7 | **Transfer to unseen electrodes is still weak:** hidden shafts score 0.50–0.60 AUC vs. 0.84–0.88 on training shafts. Zero-shot new-person scores (~0.55–0.62) match published Neuroprobe cross-subject results (~0.55–0.58). | — |

**Link to prior work.** BaRISTA (NeurIPS 2025) found Destrieux parcels beat coordinates and lobes. On our people, Destrieux has **4.7 electrodes per occupied region** and 20 mm cubes **3.9**. Its parcels may sit at the same coverage optimum rather than winning only through anatomy. The full Brain Treebank run tests this directly.

**Paper draft:** [`paper/main.pdf`](paper/main.pdf) (AAAI-27 format, rebuilt from results by `paper/build.sh`).

## Experiments and reports

| Experiment | Question | Runs | Report |
|---|---|---|---|
| Within person (cross-session) | Resolution × training data (10/30/100%), with per-electrode ID and shuffled controls | 192 | [`main_xsess.md`](spatialResolutionTesting/reports/main_xsess.md) |
| New people, zero-shot + calibrated | Leave-one-person-out; cubes 40/20/10 mm | 144 | [`main_xsubj.md`](spatialResolutionTesting/reports/main_xsubj.md) |
| New people, extended | + 80 and 5 mm, 30% electrode density, Schaefer 400/1000 soft vs. hard | 432 | [`main_xsubj_ext.md`](spatialResolutionTesting/reports/main_xsubj_ext.md) |
| Soft vs. hard, within person | Schaefer 400/1000, hard / Gaussian / random-neighbour control | 144 | [`main_soft.md`](spatialResolutionTesting/reports/main_soft.md) |
| **Held-out shafts** | Hide 25% of each person's shafts (leak-free shaft Laplacian, test on hidden shafts only); resolution × training-shaft density; test-time shuffled / unknown codes; coverage | 288 | [`heldout_shafts.md`](spatialResolutionTesting/reports/heldout_shafts.md) |
| Soft regions, Phase 0 | Source of the coverage finding (older recipe) | 84 + 576 | [`phase0_soft.md`](softRegionTesting/reports/phase0_soft.md) |
| *Running:* full Brain Treebank | New people on 10 people (+ Destrieux); held-out shafts on 7 people (+ 12.5% density, Destrieux) | 1,452 | `full_xsubj.md`, `full_heldout.md` (pending) |

Setup and diagnosis reports, in [`spatialResolutionTesting/reports/`](spatialResolutionTesting/reports/):
- [`phase0_gate.md`](spatialResolutionTesting/reports/phase0_gate.md): how the training recipe was chosen. STFT front end + session z-scoring + CAR fixed the pilot's chance-level plateau (AUC 0.52 → ~0.72).
- [`diag/collapse_diagnosis.md`](spatialResolutionTesting/reports/diag/collapse_diagnosis.md): why zero-shot cross-person training collapses. Codes become person-specific tags; we fixed it with a 20-epoch schedule.
- [`fix_pilot.md`](spatialResolutionTesting/reports/fix_pilot.md): fixes that did not work (validation-person epoch selection, code dropout).

Literature reviews, in [`reports/`](reports/):
- [Spatial encoding resolution prior work](reports/Spatial%20encoding%20resolution%20prior%20work.md): nobody crosses resolution with data amount.
- [Held out electrode generalization](reports/Held%20out%20electrode%20generalization.md): no iEEG paper tests location-only transfer to held-out shafts. The review covers the reference-leakage pitfalls the design avoids.

Every sweep file (`configs/sweeps/*.yaml`) states its analysis in the header, written before the runs.

## Repository layout

| Folder | Contents |
|---|---|
| [`spatialResolutionTesting/`](spatialResolutionTesting/) | All code (data loading, location codes, model, training, Slurm scripts, tests), the main sweeps and their reports. Start with its [README](spatialResolutionTesting/README.md). |
| [`softRegionTesting/`](softRegionTesting/) | Soft vs. hard region assignment: method, Phase 0 sweeps and report. Runs through the code above. |
| [`reports/`](reports/), [`research_notes/`](research_notes/) | Literature reviews and their notes. |

Active branch: `v2-protocol`.
