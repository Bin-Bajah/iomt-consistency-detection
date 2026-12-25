"""Training and inference time of the whole pipeline on one CPU thread, 10 repeats. Resumable."""
import json, os, platform, time, warnings
import pandas as pd
from importlib.metadata import version
from config import *
from pipelines import load, make_pipeline, SETUPS, CLASSIFIERS

df, network, folds = load()
tr, te = folds[0]["train"], folds[0]["test"]
path = RESULTS / "timing_runs.csv"
done = set()
if path.exists():
    old = pd.read_csv(path); done = set(zip(old.setup, old.classifier, old.run))
for run in range(1, 11):
    for setup in SETUPS:
        for name in CLASSIFIERS:
            if (setup, name, run) in done:
                continue
            cols = network + ([] if setup == "S1" else BIOMETRIC)
            Xtr, Xte = df.iloc[tr][cols], df.iloc[te][cols]
            pipe = make_pipeline(setup, name, network)
            t0 = time.perf_counter(); pipe.fit(Xtr, df.iloc[tr][TARGET]); t1 = time.perf_counter()
            pipe.predict_proba(Xte); t2 = time.perf_counter()
            for i in range(20):
                pipe.predict_proba(Xte.iloc[[i]])
            t3 = time.perf_counter()
            pd.DataFrame([{"setup": setup, "classifier": name, "run": run, "train_s": t1 - t0,
                           "infer_ms_per_record_batch": (t2 - t1) / len(te) * 1000,
                           "infer_ms_single_record": (t3 - t2) / 20 * 1000}]
                         ).to_csv(path, mode="a", header=not path.exists(), index=False)
    print("repeat", run, "done", flush=True)

t = pd.read_csv(path)
s = t.groupby(["setup", "classifier"])[["train_s", "infer_ms_per_record_batch", "infer_ms_single_record"]].agg(["mean", "std"])
s.columns = ["_".join(c) for c in s.columns]
s.to_csv(RESULTS / "timing_summary.csv")
try:                                                    # Linux
    cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
    ram = round(int(open("/proc/meminfo").readline().split()[1]) / 1024**2, 1)
    os_name = platform.freedesktop_os_release()["PRETTY_NAME"]
except OSError:                                         # Windows and others
    cpu, ram, os_name = [platform.processor()] * os.cpu_count(), "not read", platform.platform()
env = {"processor": cpu[0], "logical_cpus": len(cpu), "ram_gb": ram,
       "os": os_name, "python": platform.python_version(),
       "libraries": {p: version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn",
                     "xgboost", "shap", "statsmodels", "matplotlib", "seaborn", "streamlit"]}}
(RESULTS / "environment.json").write_text(json.dumps(env, indent=2))
