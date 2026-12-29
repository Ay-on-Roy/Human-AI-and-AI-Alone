"""Benjamini-Hochberg across all secondary tests, within each module. Run from the main folder."""
import re
from pathlib import Path
import pandas as pd
from h1h2 import bh

rows = []
def add_csv(module, path, label):
    if not Path(path).exists(): print("skipped:", path); return
    d = pd.read_csv(path)
    if "p" not in d: print("no p column, rerun the analysis:", path); return
    for r in d[d.p.notna()].itertuples():
        rows.append((module, label, getattr(r, "group", "all"), r.measure, r.p))

for folder, module in [(".", "A"), ("nhamcs", "A")]:          # NHAMCS counts as part of Module A
    for f in sorted(Path(folder).glob("moduleA_results_*.csv")):
        label = f"{'MIMIC' if folder == '.' else 'NHAMCS'} {f.stem.replace('moduleA_results_', '')}"
        add_csv(module, f, label)                              # subgroup differences
        txt = f.with_suffix(".txt")
        primary = folder == "." and "y_critical" in f.stem
        if txt.exists() and not primary:                       # H1/H2 outside the primary tests
            for name, p in re.findall(r"^(H[12]): .*?, p=([\d.e+-]+),", txt.read_text(), re.M):
                rows.append((module, label, "all", name, float(p)))
add_csv("B", "moduleB_results.csv", "CirCor")
for f in sorted(Path(".").glob("moduleC_results_*.csv")):
    add_csv("C", f, f.stem.replace("moduleC_results_", ""))
t = pd.DataFrame(rows, columns=["module", "analysis", "group", "measure", "p"])
t["q_BH"] = t.groupby("module").p.transform(bh)
t.to_csv("secondary_tests_BH.csv", index=False)
print(t.groupby("module").agg(tests=("p", "size"), q_below_05=("q_BH", lambda q: (q < .05).sum())))
