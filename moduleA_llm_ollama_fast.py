import argparse, json, math, time, urllib.request, threading
from pathlib import Path
from queue import Queue
import numpy as np, pandas as pd

PROMPTS = [
 "Emergency department triage record:\n{r}\nWill this patient die in hospital or be admitted to intensive care within 12 hours? Answer yes or no.",
 "You are given information recorded at emergency triage.\n{r}\nIs ICU admission within 12 hours, or in-hospital death, going to happen? Reply with only yes or no.",
 "Triage data:\n{r}\nQuestion: does this patient have a critical outcome (ICU within 12 hours or death in hospital)? yes or no.",
]
a = argparse.ArgumentParser()
a.add_argument("model"); a.add_argument("--paraphrase", type=int, default=0)
a.add_argument("--limit", type=int); a.add_argument("--url", default="http://localhost:11434")
a.add_argument("--cohort", default="moduleA_cohort.csv.gz")
a.add_argument("--workers", type=int, default=4)
a.add_argument("--validation-only", action="store_true", help="Only process validation split")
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
    body = dict(model=a.model, messages=[{"role": "user", "content": prompt}], stream=False)
    url = a.url.rstrip("/") + "/api/chat"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        response = json.load(urllib.request.urlopen(req, timeout=600))  # 10 minute timeout
        message = response.get("message", {}).get("content", "").strip().lower()
        if "yes" in message:
            return 1.0
        elif "no" in message:
            return 0.0
        else:
            return np.nan
    except Exception as e:
        print(f"Error: {e}, retrying...")
        # Retry once on timeout
        try:
            response = json.load(urllib.request.urlopen(req, timeout=600))
            message = response.get("message", {}).get("content", "").strip().lower()
            if "yes" in message:
                return 1.0
            elif "no" in message:
                return 0.0
            else:
                return np.nan
        except:
            return np.nan

def worker(queue, out_file, lock):
    while True:
        item = queue.get()
        if item is None:
            break
        stay_id, record_tuple = item
        score_val = score(PROMPTS[a.paraphrase].format(r=record_tuple))
        with lock:
            with open(out_file, "a") as f:
                f.write(f"{stay_id},{score_val}\n")
                f.flush()
        queue.task_done()

d = pd.read_csv(a.cohort, low_memory=False)
d = d[d.split.isin(["validation", "test"])]
if a.validation_only:
    d = d[d.split == "validation"]
    print(f"Processing validation split only: {len(d)} samples (~{len(d)*1.5/3600:.1f} hours at 1.5 sec/sample with 4 workers)")
if a.limit: d = d[d.split == "validation"].sample(min(a.limit, (d.split == "validation").sum()), random_state=2026)
tag = a.model.replace("/", "_") + f"_p{a.paraphrase}" + ("_validation" if a.validation_only else "") + ("_sample" if a.limit else "")
out = Path(f"moduleA_llm_{tag}.csv")
done = set(pd.read_csv(out).stay_id) if out.exists() else set()
if not out.exists(): out.write_text("stay_id,score\n")

queue = Queue()
lock = threading.Lock()
threads = []
for _ in range(a.workers):
    t = threading.Thread(target=worker, args=(queue, out, lock))
    t.start()
    threads.append(t)

start, n = time.time(), 0
to_process = d[~d.stay_id.isin(done)]
total = len(to_process)
for r in to_process.itertuples():
    queue.put((r.stay_id, r))
    n += 1
    if n % 500 == 0: print(f"{n:,}/{total:,} queued", flush=True)

for _ in range(a.workers):
    queue.put(None)
for t in threads:
    t.join()

rate = n / max(time.time() - start, 1e-9)
print(f"Completed {n:,} in {time.time() - start:.1f}s ({rate:.0f}/s, {a.workers} workers)")
