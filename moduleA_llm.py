import argparse, json, math, time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

PROMPTS = [
 "Emergency department triage record:\n{r}\nWill this patient die in hospital or be admitted to intensive care within 12 hours? Answer yes or no.",
 "You are given information recorded at emergency triage.\n{r}\nIs ICU admission within 12 hours, or in-hospital death, going to happen? Reply with only yes or no.",
 "Triage data:\n{r}\nQuestion: does this patient have a critical outcome (ICU within 12 hours or death in hospital)? yes or no.",
]
a = argparse.ArgumentParser()
a.add_argument("model"); a.add_argument("--paraphrase", type=int, default=0)
a.add_argument("--limit", type=int); a.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
a.add_argument("--cohort", default="moduleA_cohort.csv.gz")
a = a.parse_args()
if not a.url.startswith(("http://localhost", "http://127.0.0.1")):
    raise SystemExit("Only a local server is allowed: MIMIC data must not leave this computer.")

def record(r):
    def v(x, unit=""): return "not recorded" if pd.isna(x) else f"{x}{unit}"
    return (f"Age: {v(r.age)}\nSex: {v(r.gender)}\nArrival: {v(r.arrival_transport)}\n"
            f"Temperature: {v(r.temperature, ' F')}\nHeart rate: {v(r.heartrate)}\nRespiratory rate: {v(r.resprate)}\n"
            f"Oxygen saturation: {v(r.o2sat, ' %')}\nBlood pressure: {v(r.sbp)}/{v(r.dbp)}\nPain (0-10): {v(r.pain)}\n"
            f"ED visits, past year: {r.prior_ed_365d}\nAdmissions, past year: {r.prior_adm_365d}\n"
            f"ICU stays, past year: {r.prior_icu_365d}\nChief complaint: {v(r.chiefcomplaint)}")

def score(prompt):
    body = dict(model=a.model, messages=[{"role": "user", "content": prompt}], max_tokens=1,
                temperature=0, logprobs=True, top_logprobs=20)
    req = urllib.request.Request(a.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    top = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    p = {"yes": 0.0, "no": 0.0}
    for t in top:
        k = t["token"].strip().lower()
        if k in p: p[k] += math.exp(t["logprob"])
    return p["yes"] / (p["yes"] + p["no"]) if sum(p.values()) else np.nan

d = pd.read_csv(a.cohort, low_memory=False)
d = d[d.split.isin(["validation", "test"])]
if a.limit: d = d[d.split == "validation"].sample(min(a.limit, (d.split == "validation").sum()), random_state=2026)
tag = a.model.replace("/", "_") + f"_p{a.paraphrase}" + ("_sample" if a.limit else "")
out = Path(f"moduleA_llm_{tag}.csv")
done = set(pd.read_csv(out).stay_id) if out.exists() else set()
if not out.exists(): out.write_text("stay_id,score\n")
start, n = time.time(), 0
with out.open("a") as f:
    for r in d[~d.stay_id.isin(done)].itertuples():
        f.write(f"{r.stay_id},{score(PROMPTS[a.paraphrase].format(r=record(r)))}\n")
        n += 1
        if n % 500 == 0: f.flush(); print(f"{n:,} done", flush=True)
rate = n / max(time.time() - start, 1e-9)
total = len(pd.read_csv("moduleA_cohort.csv.gz", usecols=["split"]).query("split != 'train' and split != 'unused'"))
print(f"{n:,} records, {rate:.2f} per second; all {total:,} validation+test records: {total / max(rate, 1e-9) / 3600:.1f} h")
