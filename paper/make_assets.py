"""Generate every number, table and figure the paper cites, from the run results.

    cd spatialResolutionTesting && source slurm/activate_env.sh
    python ../paper/make_assets.py --set lite     # Neuroprobe Lite results (6 people)
    python ../paper/make_assets.py --set full     # full Brain Treebank (10 / 7 people)

Writes paper/generated/{numbers.tex, tab_newperson.tex, tab_heldout.tex, fig_*.pdf}.
main.tex only \\input{}s these files, so new results never need hand-edited text:
rerun this script and recompile. Each macro is defined in one place below.
Statistics follow the sweep headers: seed (and split) means per person, then an
exact sign-flip test over people.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRT = os.path.join(HERE, "..", "spatialResolutionTesting")
sys.path.insert(0, os.path.join(SRT, "scripts"))
import analyze_density as ad  # noqa: E402
from runs_table import load_runs  # noqa: E402

R = lambda *p: os.path.join(SRT, "results", *p)  # noqa: E731
SETS = {
    "lite": {"xsess": [R("main_xsess")], "soft": [R("main_soft_xsess")],
             "xsubj": [R("main_xsubj"), R("main_xsubj_ext")], "held": [R("heldout_shafts")],
             "label": "Neuroprobe Lite"},
    "full": {"xsess": [R("main_xsess")], "soft": [R("main_soft_xsess")],
             "xsubj": [R("full_xsubj")], "held": [R("full_heldout")],
             "label": "full Brain Treebank"},
}
OUT = os.path.join(HERE, "generated")
MACROS: dict[str, str] = {}


def mac(name: str, value) -> str:
    assert name.isalpha(), name
    MACROS[name] = str(value)
    return str(value)


def f3(x, sign=False):
    return "--" if x is None or not np.isfinite(x) else (f"{x:+.3f}" if sign else f"{x:.3f}")


def pfmt(p):
    return "--" if not np.isfinite(p) else f"{p:.3f}"


def labels(run_name: str) -> dict:
    return dict(p.split("-", 1) for p in run_name.split("__") if "-" in p)


def per_person_test(diff: pd.Series, level: str):
    """diff indexed by (person, replicate): person means, sign-flip over people."""
    m, p, npos, n = ad.signflip(diff.groupby(level=level).mean().to_numpy())
    return m, p, npos, n


# --------------------------------------------------------------------------- within person
def within_person(dirs):
    ad.OUTCOME = "selected"
    df = load_runs(dirs)
    dens = sorted(df["density"].unique(), key=ad.level)
    hi = dens[-1]
    mean = df.groupby(["spatial", "density"])["auc"].mean()
    for sp, nm in (("none", "None"), ("grid20", "Twenty"), ("grid20_shuffled", "Shuf"),
                   ("electrode_id", "Eid"), ("grid5", "Five")):
        mac(f"WpAuc{nm}", f3(mean.get((sp, hi), np.nan)))
    gains = []
    for d in dens:
        r = df[df["density"] == d]
        a = r[r["spatial"] == "grid20"].set_index(["subject", "seed"])["auc"]
        b = r[r["spatial"] == "grid20_shuffled"].set_index(["subject", "seed"])["auc"]
        gains.append(per_person_test((a - b).dropna(), "subject"))
    mac("WpShufGainMin", f3(min(g[0] for g in gains), True))
    mac("WpShufGainMax", f3(max(g[0] for g in gains), True))
    mac("WpShufPosMin", min(g[2] for g in gains))
    mac("WpN", gains[0][3])
    stat, p, nb = ad.perm_test(df)
    mac("WpInteraction", f3(stat, True))
    mac("WpInteractionP", f"{p:.4f}")
    sl = ad.slopes(ad.gains(df))
    lo = dens[0]
    if not sl.empty:
        mac("WpInteractionPos", int(((sl[hi] - sl[lo]) > 0).sum()))
    # figure: gain over none vs cube size per density + electrode-ID level
    g = ad.gains(df)
    eid = (df[df["spatial"] == "electrode_id"].groupby(["subject", "density"])["auc"].mean()
           - df[df["spatial"] == "none"].groupby(["subject", "density"])["auc"].mean())
    return g, eid, dens


# --------------------------------------------------------------------------- new people
def new_people(dirs):
    rows = []
    for d in dirs:
        for mp in glob.glob(os.path.join(d, "*", "metrics.json")):
            m = json.load(open(mp))
            lab = labels(m["run_name"])
            r = {"fold": lab["fold"], "density": lab.get("density", "e100"), "spatial": lab["spatial"],
                 "seed": int(m["seed"]), "zs": m["test_last"]["auc"],
                 "unk": (m.get("spatial") or {}).get("frac_weight_unknown_test_subjects")}
            for k, v in (m.get("calibration") or {}).items():
                r[{"0.1": "c10", "0.25": "c25", "1": "c100"}[k]] = v["auc"]
            rows.append(r)
    df = pd.DataFrame(rows)
    e = df[df["density"] == "e100"]
    nppl = e["fold"].nunique()
    mac("NpPeople", nppl)

    def gain(sp, col, base="none", frame=e):
        a = frame[frame["spatial"] == sp].set_index(["fold", "seed"])[col]
        b = frame[frame["spatial"] == base].set_index(["fold", "seed"])[col]
        return per_person_test((a - b).dropna(), "fold")

    m, p, npos, n = gain("grid20", "c10")
    mac("NpTwentyCalGain", f3(m, True)); mac("NpTwentyCalPos", npos); mac("NpTwentyCalP", pfmt(p))
    m, p, npos, n = gain("grid20", "zs")
    mac("NpTwentyZsGain", f3(m, True)); mac("NpTwentyZsPos", npos); mac("NpTwentyZsP", pfmt(p))
    m, p, npos, n = gain("grid20", "c100")
    mac("NpTwentyFullCalGain", f3(m, True)); mac("NpTwentyFullCalPos", npos)
    soft = [s for s in ("schaefer400_gauss3", "schaefer1000_gauss3") if s in set(e["spatial"])]
    if soft:
        best = max(soft, key=lambda s: e[e["spatial"] == s]["c10"].mean())
        m, p, npos, n = gain(best, "c10")
        mac("NpSoftCalGain", f3(m, True)); mac("NpSoftCalPos", npos); mac("NpSoftCalP", pfmt(p))
        mac("NpSoftName", {"schaefer400_gauss3": "Schaefer-400", "schaefer1000_gauss3": "Schaefer-1000"}[best])
    for atlas, nm in (("schaefer400", "Four"), ("schaefer1000", "Thousand")):
        if f"{atlas}_gauss3" in set(e["spatial"]):
            m, p, npos, n = gain(f"{atlas}_gauss3", "c10", base=f"{atlas}_hard")
            mac(f"NpSoftHard{nm}", f3(m, True)); mac(f"NpSoftHard{nm}Pos", npos); mac(f"NpSoftHard{nm}P", pfmt(p))
            u = e.groupby("spatial")["unk"].mean()
            mac(f"NpUnkHard{nm}", f"{100 * u[f'{atlas}_hard']:.0f}")
            mac(f"NpUnkSoft{nm}", f"{100 * u[f'{atlas}_gauss3']:.0f}")
    if "destrieux" in set(e["spatial"]):
        m, p, npos, n = gain("destrieux", "c10", base="grid20")
        mac("NpDestrieuxVsTwenty", f3(m, True)); mac("NpDestrieuxVsTwentyPos", npos)
    else:
        mac("NpDestrieuxVsTwenty", r"\pending{pending}"); mac("NpDestrieuxVsTwentyPos", r"\pending{?}")
    grids = e[e["spatial"].str.fullmatch(r"grid\d+")]
    for col, nm in (("zs", "Zs"), ("c10", "Cal"), ("c100", "FullCal")):
        mac(f"NpBest{nm}", grids.groupby("spatial")[col].mean().idxmax().replace("grid", "") + "~mm")
    u = e.groupby("spatial")["unk"].mean()
    for h in (40, 20, 10, 5):
        if f"grid{h}" in u:
            mac(f"NpUnk{['Forty', 'Twenty', 'Ten', 'Five'][[40, 20, 10, 5].index(h)]}", f"{100 * u[f'grid{h}']:.0f}")
    # table
    order = [s for s in ["none", "grid80", "grid40", "grid20", "grid10", "grid5", "schaefer400_hard",
                         "schaefer400_gauss3", "schaefer1000_hard", "schaefer1000_gauss3", "destrieux"]
             if s in set(e["spatial"])]
    nice = {"none": "No location", "grid80": "Cubes 80 mm", "grid40": "Cubes 40 mm", "grid20": "Cubes 20 mm",
            "grid10": "Cubes 10 mm", "grid5": "Cubes 5 mm", "schaefer400_hard": "Schaefer-400 hard",
            "schaefer400_gauss3": "Schaefer-400 soft", "schaefer1000_hard": "Schaefer-1000 hard",
            "schaefer1000_gauss3": "Schaefer-1000 soft", "destrieux": "Destrieux"}
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"Location code & Zero-shot & Cal.\ 10\% & Cal.\ 100\% & Unknown \\", r"\midrule"]
    bestcol = {c: e.groupby("spatial")[c].mean().max() for c in ("zs", "c10", "c100")}
    for sp in order:
        r = e[e["spatial"] == sp]
        cells = []
        for c in ("zs", "c10", "c100"):
            v = r[c].mean()
            s = f"{v:.3f}"
            if sp != "none":
                _, _, npos, n = gain(sp, c)
                s += f"$^{{{npos}/{n}}}$"
            cells.append(r"\textbf{" + s + "}" if abs(v - bestcol[c]) < 1e-9 else s)
        unk = "--" if sp == "none" else f"{100 * r['unk'].mean():.0f}\\%"
        L.append(f"{nice[sp]} & " + " & ".join(cells) + f" & {unk} \\\\")
        if sp in ("none", "grid5", "schaefer1000_gauss3"):
            L.append(r"\midrule")
    if L[-1] == r"\midrule":
        L.pop()
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_newperson.tex"), "w").write("\n".join(L) + "\n")
    return df


# --------------------------------------------------------------------------- held-out shafts
def heldout(dirs):
    rows = []
    for d in dirs:
        for mp in glob.glob(os.path.join(d, "*", "metrics.json")):
            m = json.load(open(mp))
            lab = labels(m["run_name"])
            ho = m.get("heldout") or {}
            for sid, auc in m["test_per_subject_auc"].items():
                r = {"subject": sid[:-1], "density": lab["density"], "spatial": lab["spatial"],
                     "split": int(lab["split"]), "seed0": int(m["seed"]), "auc": auc,
                     "coverage": (ho.get("coverage") or {}).get(sid),
                     "shared": ((ho.get("info") or {}).get(sid) or {}).get("n_shared_shafts", 0)}
                for name, t in (ho.get("tests") or {}).items():
                    key = sid if name.startswith("heldout_") else sid[:-1] if name == "train_shafts" else sid[:-1] + "a"
                    r[name] = (t.get("per_subject_auc") or {}).get(key)
                rows.append(r)
    df = pd.DataFrame(rows)
    df["seed"] = df["split"] * 100 + df["seed0"]
    df["frac_unknown_test"] = 1 - df["coverage"].astype(float)
    df["run"] = df["density"] + df["spatial"] + df["seed"].astype(str)
    dens = sorted(df["density"].unique(), key=ad.level)
    hi = dens[-1]
    mac("HoPeople", df["subject"].nunique())
    mac("HoLeaks", int(df["shared"].fillna(0).sum()))
    mac("HoReps", df.groupby(["density", "spatial", "subject"]).size().median().astype(int))
    mean = df.groupby(["spatial", "density"])["auc"].mean()
    mac("HoTrainShaftsAuc", f3(df[df["density"] == hi]["train_shafts"].mean()))
    grids = [s for s in set(df["spatial"]) if s.startswith("grid")]
    mac("HoBestCubeAuc", f3(max(mean.get((s, hi), np.nan) for s in grids)))
    mac("HoSchaeferAuc", f3(mean.get(("schaefer400_hard", hi), np.nan)))
    mac("HoNoneAuc", f3(mean.get(("none", hi), np.nan)))
    cov = df.groupby(["spatial", "density"])["coverage"].mean()
    mac("HoCovSchaefer", f3(cov.get(("schaefer400_hard", hi), np.nan)))
    mac("HoCovTwenty", f3(cov.get(("grid20", hi), np.nan)))
    mac("HoAucTwenty", f3(mean.get(("grid20", hi), np.nan)))
    # true vs shuffled cells at the densest level
    for sp, nm in (("schaefer400_hard", "SchHard"), ("schaefer400_gauss3", "SchSoft"), ("grid40", "Forty")):
        r = df[(df["spatial"] == sp) & (df["density"] == hi)].dropna(subset=["heldout_shuffled_cells"])
        if not r.empty:
            m, p, npos, n = ad.signflip((r["auc"] - r["heldout_shuffled_cells"]).groupby(r["subject"]).mean().to_numpy())
            mac(f"HoShuf{nm}", f3(m, True)); mac(f"HoShuf{nm}Pos", npos); mac(f"HoShuf{nm}P", pfmt(p))
    # resolution x density
    ad.OUTCOME = "selected"
    g = ad.gains(df[df["spatial"].str.fullmatch(r"grid\d+") | (df["spatial"] == "none")].copy())
    slope, xs, bs = ad.vertex_regression(g)
    for d, nm in zip(dens, ["A", "B", "C", "D"]):
        mac(f"HoVertex{nm}", f"{ad.H_MAX / 2 ** xs[ad.level(d)]:.0f}")
        mac(f"HoDens{nm}", f"{ad.level(d):g}")
    mac("HoNDens", len(dens))
    mac("HoShift", f3(slope, True).replace("0.", "0.")[:5])
    mac("HoShiftP", f"{np.mean(bs > 0):.2f}" if len(bs) else "--")
    stat, p, nb = ad.perm_test(df[df["spatial"].str.fullmatch(r"grid\d+") | (df["spatial"] == "none")].copy())
    mac("HoInteraction", f3(stat, True)); mac("HoInteractionP", f"{p:.3f}")
    sl = ad.slopes(g)
    if not sl.empty:
        mac("HoInteractionPos", int(((sl[hi] - sl[dens[0]]) > 0).sum()))
    # soft - hard by density
    for d, nm in ((dens[0], "Lo"), (hi, "Hi")):
        r = df[df["density"] == d]
        a = r[r["spatial"] == "schaefer400_gauss3"].set_index(["subject", "seed"])["auc"]
        b = r[r["spatial"] == "schaefer400_hard"].set_index(["subject", "seed"])["auc"]
        m, p, npos, n = per_person_test((a - b).dropna(), "subject")
        mac(f"HoSoftHard{nm}", f3(m, True)); mac(f"HoSoftHard{nm}Pos", npos)
    sm = df.groupby(["subject", "density", "spatial", "split"])["auc"].mean()
    mac("HoSplitSd", f3(sm.groupby(["subject", "density", "spatial"]).std(ddof=1).median()))
    mac("HoSeedSd", f3(df.groupby(["subject", "density", "spatial", "split"])["auc"].std(ddof=1).median()))
    # table: AUC per density + coverage at densest + true - shuffled at densest
    order = [s for s in ["none", "grid80", "grid40", "grid20", "grid10", "grid5", "schaefer400_hard",
                         "schaefer400_gauss3", "destrieux"] if s in set(df["spatial"])]
    nice = {"none": "No location", "grid80": "Cubes 80 mm", "grid40": "Cubes 40 mm", "grid20": "Cubes 20 mm",
            "grid10": "Cubes 10 mm", "grid5": "Cubes 5 mm", "schaefer400_hard": "Schaefer-400 hard",
            "schaefer400_gauss3": "Schaefer-400 soft", "destrieux": "Destrieux"}
    head = " & ".join(f"{ad.level(d):g}\\%" for d in dens)
    L = [r"\begin{tabular}{l" + "c" * len(dens) + "cc}", r"\toprule",
         r" & \multicolumn{" + str(len(dens)) + r"}{c}{Held-out AUC, training shafts kept} & \multicolumn{2}{c}{At " + f"{ad.level(hi):g}" + r"\%} \\",
         r"\cmidrule(lr){2-" + str(len(dens) + 1) + r"}\cmidrule(lr){" + str(len(dens) + 2) + "-" + str(len(dens) + 3) + "}",
         r"Location code & " + head + r" & Cov. & True$-$swap \\", r"\midrule"]
    for sp in order:
        cells = [f"{mean.get((sp, d), np.nan):.3f}" for d in dens]
        c = "--" if sp == "none" else f"{cov.get((sp, hi), np.nan):.2f}"
        r = df[(df["spatial"] == sp) & (df["density"] == hi)].dropna(subset=["heldout_shuffled_cells"]) \
            if "heldout_shuffled_cells" in df else pd.DataFrame()
        if sp == "none" or r.empty:
            t = "--"
        else:
            m, p, npos, n = ad.signflip((r["auc"] - r["heldout_shuffled_cells"]).groupby(r["subject"]).mean().to_numpy())
            t = f"{m:+.3f}$^{{{npos}/{n}}}$"
        L.append(f"{nice[sp]} & " + " & ".join(cells) + f" & {c} & {t} \\\\")
        if sp in ("none", "grid5"):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_heldout.tex"), "w").write("\n".join(L) + "\n")
    return df, g, dens, xs


# --------------------------------------------------------------------------- figures
def figures(wp, npdf, ho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6})
    cols = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    sizes = [80, 40, 20, 10, 5]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.0), constrained_layout=True)
    # (a) within person
    g, eid, dens = wp
    ax = axs[0]
    for d, c in zip(dens, cols[1:] if len(dens) == 3 else cols):
        r = g[g["density"] == d].groupby("h")["gain"].agg(["mean", "sem"]).reindex(sizes)
        ax.errorbar(range(len(sizes)), r["mean"], r["sem"], color=c, marker="o", ms=2.5, lw=1, capsize=1.5,
                    label=f"{ad.level(d):g}% data")
        ax.plot(len(sizes) - 0.6, eid.xs(d, level="density").mean(), marker="*", color=c, ms=5)
    ax.set_xticks(range(len(sizes)), [str(s) for s in sizes])
    ax.set_xlabel("cube size (mm)  [* = per-electrode ID]"); ax.set_ylabel("AUC gain over no location")
    ax.set_title("(a) Same person, new movie", loc="left", fontsize=7)
    ax.axhline(0, color="0.6", lw=0.5); ax.legend(frameon=False, fontsize=6)
    # (b) new people
    ax = axs[1]
    e = npdf[npdf["density"] == "e100"]
    for col, c, lab in (("zs", "0.6", "zero-shot"), ("c10", cols[2], "calibrated 10%"), ("c100", cols[3], "calibrated 100%")):
        base = e[e["spatial"] == "none"].set_index(["fold", "seed"])[col]
        ys, es = [], []
        for h in sizes:
            dd = (e[e["spatial"] == f"grid{h}"].set_index(["fold", "seed"])[col] - base).dropna().groupby(level="fold").mean()
            ys.append(dd.mean()); es.append(dd.sem())
        ax.errorbar(range(len(sizes)), ys, es, color=c, marker="o", ms=2.5, lw=1, capsize=1.5, label=lab)
    ax.set_xticks(range(len(sizes)), [str(s) for s in sizes]); ax.set_xlabel("cube size (mm)")
    ax.set_title(f"(b) New people ({e['fold'].nunique()})", loc="left", fontsize=7)
    ax.axhline(0, color="0.6", lw=0.5); ax.legend(frameon=False, fontsize=6)
    # (c) held-out shafts
    ax = axs[2]
    hdf, hg, hdens, xs = ho
    cc = cols[-len(hdens):] if len(hdens) <= 4 else cols
    for d, c in zip(hdens, cc):
        r = hg[hg["density"] == d].groupby("h")["gain"].agg(["mean", "sem"]).reindex(sizes)
        ax.errorbar(range(len(sizes)), r["mean"], r["sem"], color=c, marker="o", ms=2.5, lw=1, capsize=1.5,
                    label=f"{ad.level(d):g}% shafts")
        v = ad.H_MAX / 2 ** xs[ad.level(d)]
        ax.axvline(np.interp(np.log2(v), np.log2(sizes[::-1]), range(len(sizes))[::-1]), color=c, lw=0.6, ls=":")
    ax.set_xticks(range(len(sizes)), [str(s) for s in sizes]); ax.set_xlabel("cube size (mm)  [: = fitted best]")
    ax.set_title(f"(c) Held-out shafts ({hdf['subject'].nunique()} people)", loc="left", fontsize=7)
    ax.axhline(0, color="0.6", lw=0.5); ax.legend(frameon=False, fontsize=6)
    fig.savefig(os.path.join(OUT, "fig_curves.pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="lite")
    a = ap.parse_args()
    S = SETS[a.set]
    os.makedirs(OUT, exist_ok=True)
    mac("DataSet", S["label"])

    def pick(part):
        """Use this set's results if any have finished, else fall back to Lite (and say so)."""
        n = sum(len(glob.glob(os.path.join(d, "*", "metrics.json"))) for d in S[part])
        if n == 0 and a.set != "lite":
            print(f"[make_assets] {part}: no finished {a.set} runs, using Lite")
            return SETS["lite"][part]
        print(f"[make_assets] {part}: {n} finished runs")
        return S[part]
    wp = within_person(pick("xsess"))
    npdf = new_people(pick("xsubj"))
    ho = heldout(pick("held"))
    figures(wp, npdf, ho)
    with open(os.path.join(OUT, "numbers.tex"), "w") as f:
        f.write(f"% generated by paper/make_assets.py --set {a.set}; do not edit by hand\n")
        for k, v in MACROS.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"{len(MACROS)} macros -> {OUT}/numbers.tex")
    for k, v in MACROS.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
