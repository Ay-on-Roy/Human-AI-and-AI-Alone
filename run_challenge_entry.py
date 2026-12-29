"""Run a public PhysioNet Challenge 2022 entry on your CirCor folds (reference model).

python run_challenge_entry.py ENTRY_FOLDER CIRCOR_FOLDER circor_folds.csv [--reps 1]
ENTRY_FOLDER holds the team's train_model.py and run_model.py, with its requirements installed.
"""
import argparse, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

a = argparse.ArgumentParser(); a.add_argument("entry"); a.add_argument("data"); a.add_argument("folds")
a.add_argument("--reps", type=int, default=1); a = a.parse_args()
entry, src = Path(a.entry).resolve(), Path(a.data).resolve() / "training_data"
folds = pd.read_csv(a.folds); name = entry.name; work = Path("challenge_work").resolve() / name
files_by_patient = {}
for source_file in src.iterdir():
    patient_id = source_file.name.split("_", 1)[0] if "_" in source_file.name else source_file.stem
    files_by_patient.setdefault(patient_id, []).append(source_file)
out = folds[["patient_id"]].copy()
for rep in range(a.reps):
    prob = pd.Series(np.nan, index=folds.patient_id)
    for k in range(5):
        base = work / f"r{rep}f{k}"
        if base.exists(): shutil.rmtree(base)
        for part in ("train", "test", "model", "out"): (base / part).mkdir(parents=True)
        for pid, fold in zip(folds.patient_id, folds[f"rep{rep}"]):
            dest = base / ("test" if fold == k else "train")
            for f in files_by_patient.get(str(pid), []):
                if f.suffix == ".tsv" and fold == k: continue      # segmentation labels stay hidden
                if f.suffix == ".txt" and fold == k:     # hide the labels from the test fold
                    lines = f.read_text().splitlines()
                    hidden = ("#Murmur", "#Outcome", "#Most audible", "#Systolic", "#Diastolic", "#Campaign", "#Additional")
                    (dest / f.name).write_text("\n".join(l for l in lines if not l.startswith(hidden)) + "\n")
                else: shutil.copy(f, dest / f.name)
        subprocess.run([sys.executable, "train_model.py", base / "train", base / "model"], cwd=entry, check=True)
        subprocess.run([sys.executable, "run_model.py", base / "model", base / "test", base / "out"], cwd=entry, check=True)
        for f in (base / "out").rglob("*.csv"):
            lines = f.read_text().splitlines()
            classes = [c.strip() for c in lines[1].split(",")]
            prob[int(lines[0].lstrip("#"))] = float(lines[3].split(",")[classes.index("Abnormal")])
        print(f"repeat {rep} fold {k} done", flush=True)
    if prob.isna().any(): sys.exit(f"{int(prob.isna().sum())} patients have no prediction")
    out[f"rep{rep}"] = prob.values
    out.to_csv(f"circor_ref_{name}.csv", index=False)
    y = pd.read_csv(Path(a.data) / "training_data.csv").set_index("Patient ID").loc[folds.patient_id].Outcome == "Abnormal"
    print(f"{name} repeat {rep}: AUROC {roc_auc_score(y, prob.values):.3f}")
