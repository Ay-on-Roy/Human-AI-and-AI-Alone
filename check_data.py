"""Data-quality check for the Human + AI vs AI Alone study.
Runs locally, sends nothing anywhere. The report holds only summary counts.

Usage:  pip install pandas numpy wfdb
        python check_data.py "/path/to/folder/that/holds/all/datasets"
"""
import sys, re, traceback
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "datasets").expanduser()
OUT = []

def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True); OUT.append(line)

def head(t): say("\n" + "=" * 8, t, "=" * 8)
def pct(x): return f"{100 * x:.2f}%"
def find(name): return sorted(p for p in ROOT.rglob(name + "*") if p.name in (name, name + ".gz"))
def pick(paths, tag):
    tagged = [p for p in paths if tag in str(p)]
    return (tagged or paths or [None])[0]

def read(p, cols=None, dates=()):
    have = pd.read_csv(p, nrows=0).columns
    missing = [c for c in (cols or []) if c not in have]
    if missing: say("  MISSING COLUMNS in", p.name, missing)
    use = [c for c in cols if c in have] if cols else None
    df = pd.read_csv(p, usecols=use, low_memory=False)
    for d in dates:
        if d in df: df[d] = pd.to_datetime(df[d], errors="coerce")
    return df

# ---------------- MIMIC ----------------
def mimic():
    head("MIMIC-IV")
    patients = find("patients.csv")
    say("patients tables found:", len(patients))
    for p in patients:
        d = read(p, ["subject_id", "anchor_year_group"])
        say(f"  {p.parent.parent.name}: {len(d):,} patients, groups:",
            sorted(d.anchor_year_group.dropna().unique()))
    for t in ["admissions", "icustays", "diagnoses_icd", "d_items", "inputevents", "procedureevents"]:
        say(f"  {t}: {len(find(t + '.csv'))} file(s)")

    head("MIMIC-IV-ED (needed for Module A)")
    ed_p, tri_p = find("edstays.csv"), find("triage.csv")
    if not ed_p or not tri_p:
        say("  NOT FOUND: edstays.csv / triage.csv. Module A cannot run without MIMIC-IV-ED 2.2.")
        return
    ed = read(pick(ed_p, "2.2"), ["subject_id", "hadm_id", "stay_id", "intime", "outtime",
                                  "arrival_transport", "disposition"], ["intime", "outtime"])
    tri = read(pick(tri_p, "2.2"), ["subject_id", "stay_id", "temperature", "heartrate", "resprate",
                                    "o2sat", "sbp", "dbp", "pain", "acuity", "chiefcomplaint"])
    say(f"ED stays: {len(ed):,} | patients: {ed.subject_id.nunique():,}")
    say("duplicate stay_id: edstays", ed.stay_id.duplicated().sum(), "| triage", tri.stay_id.duplicated().sum())
    say("outtime before intime:", int((ed.outtime < ed.intime).sum()))
    say("disposition:", ed.disposition.value_counts(dropna=False).to_dict())
    d = ed.merge(tri.drop(columns="subject_id"), on="stay_id", how="left")
    say("acuity distribution:", d.acuity.value_counts(dropna=False).sort_index().to_dict())

    say("\nTriage fields (missing % / implausible % of recorded values):")
    ranges = {"temperature": (90, 110), "heartrate": (20, 250), "resprate": (4, 70),
              "o2sat": (50, 100), "sbp": (50, 300), "dbp": (20, 200)}
    for c, (lo, hi) in ranges.items():
        v = pd.to_numeric(d[c], errors="coerce"); r = v.dropna()
        say(f"  {c}: {pct(v.isna().mean())} / {pct((~r.between(lo, hi)).mean())}")
    pain = pd.to_numeric(d.pain, errors="coerce")
    say(f"  pain: {pct(d.pain.isna().mean())} blank, {pct((d.pain.notna() & pain.isna()).mean())} text, "
        f"{pct((pain.notna() & ~pain.between(0, 10)).mean())} outside 0-10")
    say(f"  chiefcomplaint missing: {pct(d.chiefcomplaint.isna().mean())}")

    for p in patients:
        version = p.parent.parent
        adm_p = [a for a in find("admissions.csv") if version in a.parents]
        icu_p = [a for a in find("icustays.csv") if version in a.parents]
        head(f"Module A feasibility using {version.name}")
        if not adm_p or not icu_p:
            say("  admissions or icustays missing in this folder"); continue
        pat = read(p, ["subject_id", "anchor_year_group"])
        adm = read(adm_p[0], ["subject_id", "hadm_id", "hospital_expire_flag"])
        icu = read(icu_p[0], ["subject_id", "intime"], ["intime"]).rename(columns={"intime": "icu_in"})
        linked = ed.hadm_id.dropna()
        say(f"ED hadm_id found in admissions: {pct(linked.isin(adm.hadm_id).mean())}")
        say(f"ED patients found in patients: {pct(ed.subject_id.isin(pat.subject_id).mean())}")
        m = d[d.acuity.notna()]
        x = m[["stay_id", "subject_id", "intime"]].merge(icu, on="subject_id")
        h = (x.icu_in - x.intime).dt.total_seconds() / 3600
        icu12 = m.stay_id.isin(x[h.between(0, 12)].stay_id)
        died = m.hadm_id.isin(adm[adm.hospital_expire_flag == 1].hadm_id) | (m.disposition == "EXPIRED")
        m = m.assign(y=(icu12 | died)).merge(pat, on="subject_id", how="left")
        g = m.groupby("anchor_year_group", dropna=False).y.agg(["size", "sum", "mean"])
        for name, row in g.iterrows():
            say(f"  {name}: stays {int(row['size']):,} | critical outcomes {int(row['sum']):,} ({pct(row['mean'])})")
        n = int(m[m.anchor_year_group == "2017 - 2019"].y.sum())
        say(f"GATE (>=1,000 test-period events): {n:,} -> {'PASS' if n >= 1000 else 'FAIL'}")

# ---------------- CirCor ----------------
def circor():
    head("CirCor (Module B)")
    f = find("training_data.csv")
    if not f: say("  training_data.csv NOT FOUND"); return
    d = pd.read_csv(f[0]); base = f[0].parent / "training_data"
    say("patients:", len(d), "| duplicate IDs:", d["Patient ID"].duplicated().sum())
    for c in ["Murmur", "Outcome", "Campaign", "Age", "Sex"]:
        if c in d: say(f"  {c}:", d[c].value_counts(dropna=False).to_dict())
    if "Additional ID" in d: say("  patients with a second-campaign ID:", int(d["Additional ID"].notna().sum()))
    wav = list(base.glob("*.wav"))
    say("wav files:", len(wav), "| empty:", sum(w.stat().st_size <= 44 for w in wav),
        "| without .hea:", sum(not w.with_suffix(".hea").exists() for w in wav))
    ids = {w.name.split("_")[0] for w in wav}
    say("patients with no recording:", sum(str(i) not in ids for i in d["Patient ID"]))
    n = int((d.Outcome == "Abnormal").sum())
    say(f"GATE (>=150 abnormal): {n} -> {'PASS' if n >= 150 else 'FAIL'} (runnable Challenge entry: check separately)")

# ---------------- CTU-UHB ----------------
def ctg():
    head("CTU-UHB CTG (Module C)")
    heas = [h for h in ROOT.rglob("*.hea") if re.fullmatch(r"[12]\d{3}", h.stem)]
    say("records:", len(heas), "(expected 552) | without .dat:", sum(not h.with_suffix(".dat").exists() for h in heas))
    rows = {}
    for h in heas:
        kv = {}
        for line in h.read_text(errors="ignore").splitlines():
            m = re.match(r"#\s*([A-Za-z0-9 .()/_-]+?)\s+(-?\d+(?:\.\d+)?|NaN)\s*$", line)
            if m: kv[m.group(1)] = float(m.group(2))
        rows[h.stem] = kv
    d = pd.DataFrame.from_dict(rows, orient="index")
    for c in ["pH", "BDecf", "Apgar1", "Apgar5"]:
        if c in d: say(f"  {c}: missing {int(d[c].isna().sum())}, min {d[c].min()}, median {d[c].median()}, max {d[c].max()}")
        else: say(f"  {c}: NOT FOUND in headers")
    if "pH" in d: say("  pH < 7.15:", int((d.pH < 7.15).sum()), "| pH < 7.05:", int((d.pH < 7.05).sum()))
    try:
        import wfdb
        miss = []
        for h in heas:
            r = wfdb.rdrecord(str(h.with_suffix("")))
            s = r.p_signal[:, r.sig_name.index("FHR")]
            miss.append(np.mean(~((s >= 50) & (s <= 200))))
        miss = np.array(miss)
        say(f"  FHR invalid share per record: median {pct(np.median(miss))}, records >50% invalid: {int((miss > .5).sum())}")
    except ImportError:
        say("  (signal quality skipped: pip install wfdb)")

    head("CTG expert annotations")
    files = [p for p in ROOT.rglob("*") if p.is_file() and "expert" in str(p.relative_to(ROOT)).lower()]
    say("files:", len(files), "| types:", pd.Series([p.suffix.lower() for p in files]).value_counts().to_dict())
    for p in [p for p in files if p.suffix.lower() in (".csv", ".txt")][:5]:
        try:
            a = pd.read_csv(p, sep=None, engine="python")
            say(f"  {p.name}: {len(a):,} rows, columns {list(a.columns)[:12]}")
            if {"rec_id", "expert_id", "eval_step4"} <= set(a.columns):
                v = a[a.eval_step4.isin([1, 2, 3])]
                n = v.groupby("rec_id").expert_id.nunique()
                say("  experts:", a.expert_id.nunique(), "| records:", a.rec_id.nunique(),
                    "| records with >=3 experts:", int((n >= 3).sum()), "-> GATE",
                    "PASS" if (n >= 3).sum() >= 276 else "FAIL")
                say("  eval_step4 values:", a.eval_step4.value_counts(dropna=False).to_dict())
        except Exception as e:
            say(f"  {p.name}: could not read ({type(e).__name__})")

if not ROOT.is_dir():
    sys.exit(f"Folder not found: {ROOT}")
for step in (mimic, circor, ctg):
    try:
        step()
    except Exception as e:  # message is left out of the report: it could contain data values
        traceback.print_exc()
        say(f"  ERROR in {step.__name__}: {type(e).__name__} (details on screen only)")
Path("data_quality_report.txt").write_text("\n".join(OUT), encoding="utf-8")
print("\nSaved: data_quality_report.txt")