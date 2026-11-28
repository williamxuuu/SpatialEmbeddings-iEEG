"""Gate for full_xsubj / full_heldout: the 10-run concurrent smoke test on full Brain
Treebank (configs/sweeps/smoke_full.yaml).

    python scripts/check_smoke_full.py results/smoke_full      # exit 0 = PASS

On top of check_smoke_ext's checks: held-out runs cover 7 people (incl. person 6);
each new-person run tests the right person and trains on all 9 others (5, 6, 8, 9
included: n_train_windows large enough); Destrieux builds.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_smoke_ext as ce  # noqa: E402

# training windows when one Lite person is held out: >= 13 recordings x ~3500 (Lite is
# 10 x 3500 = ~35000 for 5 training people); 45000 means the new people are in
MIN_TRAIN_WINDOWS = 45000


def extra(runs, fails):
    for name, m in runs.items():
        if name.startswith("held") and "btb06h" not in m["test_per_subject_auc"]:
            fails.append(f"{name}: person 6 missing from the held-out test")
        if name.startswith("xsubj"):
            want = "btb" + name.split("_")[1][2:]
            got = sorted(m["test_per_subject_auc"])
            if got != [want]:
                fails.append(f"{name}: tested on {got}, expected [{want}]")
            n = m.get("n_train_windows") or 0
            dens = name.split("_")[2]
            print(f"    {name}: {n} training windows")
            if dens == "e100" and name.split("_")[1] in ("ho01", "ho03", "ho07") and n < MIN_TRAIN_WINDOWS:
                fails.append(f"{name}: only {n} training windows (new people missing?)")
        if "destrieux" in name and (m["spatial"].get("n_regions") or 0) < 50:
            fails.append(f"{name}: Destrieux has {m['spatial'].get('n_regions')} regions")


if __name__ == "__main__":
    sys.exit(ce.main(sys.argv[1], n_held=7, max_sec=150.0, extra=extra))
