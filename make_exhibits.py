"""Table 1 and Figures 1-4 of the plan. Run from your main folder after the analyses.
python make_exhibits.py [--training path/to/training_data.csv]
Uses whatever result files exist and says what it skipped. Writes to exhibits/.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

a = argparse.ArgumentParser(); a.add_argument("--training", default="datasets/circor-heart-sound-1.0.3/training_data.csv"); a = a.parse_args()
OUT = Path("exhibits"); OUT.mkdir(exist_ok=True)
WF = {"W1_human": "Human", "W2_AI_with_H": "AI with human", "W3_defer20": "Deferral", "W4_safety_net": "Safety net"}

def read(p, **k):
    if Path(p).exists(): return pd.read_csv(p, low_memory=False, **k)
    print("skipped (not found):", p); return None

def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=300); fig.savefig(OUT / f"{name}.pdf"); plt.close(fig); print("wrote", name)

# ---- Table 1 ----
rows = []
for label, path in [("A: MIMIC-IV-ED", "moduleA_cohort.csv.gz"), ("A: NHAMCS", "nhamcs/moduleA_cohort.csv.gz")]:
    d = read(path)
    if d is None: continue
    for s, x in d[d.split != "unused"].groupby("split"):
        rows.append((label, s, len(x), x.subject_id.nunique(), x.age.mean(), 100 * (x.gender == "F").mean(), int(x.y_critical.sum()), 100 * x.y_critical.mean()))
t = read(a.training)
if t is not None:
    y = t.Outcome == "Abnormal"
    rows.append(("B: CirCor", "cross-validation", len(t), len(t), np.nan, 100 * (t.Sex == "Female").mean(), int(y.sum()), 100 * y.mean()))
c = read("ctg_features.csv")
if c is not None:
    y = c.pH < 7.15
    rows.append(("C: CTU-UHB", "cross-validation", len(c), len(c), np.nan, np.nan, int(y.sum()), 100 * y.mean()))
pd.DataFrame(rows, columns=["cohort", "split", "cases", "clusters", "mean_age", "female_pct", "events", "prevalence_pct"]).round(2).to_csv(OUT / "table1.csv", index=False)

# ---- Figure 1: design ----
fig, ax = plt.subplots(figsize=(9, 4)); ax.axis("off"); ax.set_xlim(0, 3); ax.set_ylim(0, 4)
cells = [["Domain", "H (human)", "A (AI)", "Y (truth)"],
         ["ED triage", "triage acuity", "model on triage-time data", "death or ICU within 12 h"],
         ["Heart sounds", "murmur label", "model on recordings", "clinical outcome"],
         ["CTG", "obstetrician rating", "model on FHR and contractions", "umbilical pH < 7.15"]]
for i, row in enumerate(cells):
    for j, text in enumerate(row):
        ax.text(j * .85 + .25, 3.5 - i, text, ha="center", va="center", fontsize=9, weight="bold" if i == 0 or j == 0 else "normal",
                bbox=dict(boxstyle="round", fc="white" if i == 0 or j == 0 else "#e8eef7", ec="grey"))
save(fig, "figure1_design")

# ---- Figure 2: H1 ----
res = {"ED (MIMIC)": read("moduleA_results_y_critical.csv"), "ED (NHAMCS)": read("nhamcs/moduleA_results_y_critical.csv"),
       "Heart sounds": read("moduleB_results.csv"), "CTG": read("moduleC_results_y_ph715.csv")}
h1 = []
for k, r in res.items():
    if r is None: continue
    if "group" in r: r = r[r.group == "all"]
    x = r[r.measure == "H1_dlogloss"].iloc[0]
    h1.append((k, x.get("estimate", x.get("mean_over_experts")), x.ci_low, x.ci_high))
strata = read("moduleA_strata_y_critical.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for i, (k, e, lo, hi) in enumerate(h1):
    axes[0].plot([lo, hi], [i, i], "k"); axes[0].plot(e, i, "ko")
axes[0].set_yticks(range(len(h1)), [x[0] for x in h1]); axes[0].axvline(0, ls=":", color="grey")
axes[0].set_xlabel("log-loss change from adding the human")
if strata is not None and len(strata):
    s = strata[strata.q < .05]
    axes[1].scatter(s.stratum // 100 + 1, s.odds_ratio, s=10 + 40 * s.events / max(s.events.max(), 1))
    axes[1].set_yscale("log"); axes[1].axhline(1, ls=":", color="grey")
    axes[1].set_xlabel("AI risk decile"); axes[1].set_ylabel("odds ratio per acuity level"); axes[1].set_title("strata with human signal (ED)")
save(fig, "figure2_H1")

# ---- Figure 3: workflow frontier ----
def curve(y, s):
    o = np.argsort(-s, kind="stable")
    return np.arange(1, len(y) + 1) / len(y), np.cumsum(y[o]) / y.sum()

def oracle(y, H, s):
    ai = np.zeros(len(y), bool); ai[np.argsort(-s, kind="stable")[:H.sum()]] = True
    f = np.where(y == 1, H | ai, H & ai)
    return f.mean(), f[y == 1].mean()

panels = []
for k, folder in [("ED (MIMIC)", "."), ("ED (NHAMCS)", "nhamcs")]:
    c = read(f"{folder}/moduleA_cohort.csv.gz", usecols=["stay_id", "acuity", "y_critical"])
    p = read(f"{folder}/moduleA_preds_y_critical.csv.gz")
    r = res[k]
    if c is None or p is None or r is None: continue
    ai = "A_T" if "A_T" in p else "A_S"     # the arm your test log names
    log = (Path(folder) / "moduleA_test_log_y_critical.txt").read_text()
    ai = log.split("AI = ")[1].split()[0]
    m = p[p.split == "test"].merge(c, on="stay_id")
    y, s, H = m.y_critical.values, (m[ai] + 1e-7 * m[ai + "_raw"]).values, (m.acuity <= 2).values
    v = r[r.group == "all"].set_index("measure").estimate
    panels.append((k, curve(y, s), {n: (v[f"{n}_flag_rate"], v[f"{n}_sens"]) for n in WF}, oracle(y, H, s)))
oof = read("circor_ai_oof.csv")
if oof is not None and t is not None and res["Heart sounds"] is not None:
    info = t.set_index("Patient ID").loc[oof.patient_id]
    y = (info.Outcome == "Abnormal").astype(int).values; H = (info.Murmur != "Absent").values
    s = oof.filter(like="rep").mean(axis=1).values
    v = res["Heart sounds"]; v = v[v.group == "all"].set_index("measure").estimate
    panels.append(("Heart sounds", curve(y, s), {n: (v[f"{n}_referral_rate"], v[f"{n}_sens"]) for n in WF}, oracle(y, H, s)))
ctg = read("ctg_ai_y_ph715.csv")
if ctg is not None and res["CTG"] is not None:
    y = ctg.y.values; s = ctg.filter(regex="^A_rep").mean(axis=1).values
    v = res["CTG"].set_index("measure").mean_over_experts
    panels.append(("CTG", curve(y, s), {n: (v[f"{n}_flag_rate"], v[f"{n}_sens"]) for n in WF}, None))
if panels:
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4), squeeze=False)
    for ax, (k, cv, pts, orc) in zip(axes[0], panels):
        ax.plot(*cv, label="AI alone (W0)", color="grey")
        for (n, label), marker in zip(WF.items(), "os^D"):
            ax.scatter(*pts[n], marker=marker, label=label)
        if orc: ax.scatter(*orc, marker="*", s=90, label="Oracle")
        ax.set_title(k); ax.set_xlabel("flag rate"); ax.set_ylabel("sensitivity")
    axes[0][0].legend(fontsize=8)
    save(fig, "figure3_frontier")

# ---- Figure 4: under-triage by subgroup (Module A) ----
r = res["ED (MIMIC)"]
if r is not None:
    r = r[~r.group.str.contains("minus")]
    groups = [g for g in r.group.unique() if g != "excl_LWBS_eloped"]
    fig, ax = plt.subplots(figsize=(8, .5 * len(groups) + 1.5))
    for j, ((n, label), marker) in enumerate(zip(WF.items(), "os^D")):
        x = r[r.measure == f"{n}_under_triage"].set_index("group").loc[groups]
        pos = np.arange(len(groups)) + (j - 1.5) * .18
        ax.errorbar(x.estimate, pos, xerr=[x.estimate - x.ci_low, x.ci_high - x.estimate], fmt=marker, ms=4, label=label)
    ax.set_yticks(range(len(groups)), groups); ax.invert_yaxis(); ax.set_xlabel("under-triage (1 - sensitivity)"); ax.legend(fontsize=8)
    save(fig, "figure4_undertriage")
