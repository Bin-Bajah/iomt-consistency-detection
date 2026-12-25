"""Test 1: repeated stratified 5x5 cross-validation. Resumable.
Usage: python run_test1.py <shard> <number_of_shards>"""
import sys, tempfile, time, warnings
import numpy as np, pandas as pd
from joblib import Memory
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, roc_auc_score)
from config import *
from pipelines import load, make_pipeline, SETUPS, CLASSIFIERS

warnings.filterwarnings("ignore", category=FutureWarning)


def metrics(y, proba, category):
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"attack_recall": tp / (tp + fn), "normal_recall": tn / (tn + fp),
           "false_alarm_rate": fp / (fp + tn), "precision": tp / (tp + fp) if tp + fp else 0.0,
           "f1_attack": f1_score(y, pred, zero_division=0),
           "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
           "mcc": matthews_corrcoef(y, pred), "pr_auc": average_precision_score(y, proba),
           "roc_auc": roc_auc_score(y, proba), "accuracy": accuracy_score(y, pred),
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    for name, key in (("Spoofing", "recall_spoofing"), ("Data Alteration", "recall_alteration")):
        out[key] = float(pred[category == name].mean())
    return out


def run(shard, n_shards):
    df, network, folds = load()
    y, cat = df[TARGET].to_numpy(), df[CATEGORY].to_numpy()
    out_dir = RESULTS / "test1_runs"; prob_dir = out_dir / "proba"
    prob_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(i, s) for i in range(len(folds)) for s in SETUPS]
    for i, setup in jobs[shard::n_shards]:
        memory = Memory(f"{tempfile.gettempdir()}/iomt_cache/{shard}", verbose=0)
        f = folds[i]; tr, te = np.array(f["train"]), np.array(f["test"])
        cols = network + ([] if setup == "S1" else BIOMETRIC)
        for name in CLASSIFIERS:
            tag = f"{setup}_{name}_r{f['repeat']}f{f['fold']}"
            target = out_dir / f"{tag}.csv"
            if target.exists():
                continue
            pipe = make_pipeline(setup, name, network, memory=memory)
            t0 = time.perf_counter()
            pipe.fit(df.iloc[tr][cols], y[tr])
            t1 = time.perf_counter()
            proba = pipe.predict_proba(df.iloc[te][cols])[:, 1]
            row = {"setup": setup, "classifier": name, "repeat": f["repeat"], "fold": f["fold"],
                   **metrics(y[te], proba, cat[te])}
            np.save(prob_dir / f"{tag}.npy", proba)
            pd.DataFrame([row]).to_csv(target.with_suffix(".tmp"), index=False)
            target.with_suffix(".tmp").rename(target)
            print(tag, f"mcc={row['mcc']:.3f} fit={t1 - t0:.0f}s", flush=True)
        memory.clear(warn=False)


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
