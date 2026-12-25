"""SHAP values on the test part of the five folds of repetition 1. Resumable.
Usage: python stage4_shap.py <shard> <number_of_shards>"""
import sys, warnings
import numpy as np, shap
from config import *
from consistency import N_BIO
from pipelines import load, make_pipeline

OUT = RESULTS / "shap_values"

def main(shard, n):
    OUT.mkdir(exist_ok=True)
    df, network, folds = load()
    cols = network + BIOMETRIC
    jobs = [(c, s, i) for c in ("XGBoost", "RandomForest") for s in ("S3", "S2") for i in range(5)]
    for name, setup, i in jobs[shard::n]:
        path = OUT / f"{name}_{setup}_f{i+1}.npz"
        if path.exists():
            continue
        tr, te = folds[i]["train"], folds[i]["test"]
        pipe = make_pipeline(setup, name, network).fit(df.iloc[tr][cols], df.iloc[tr][TARGET])
        X = df.iloc[te][cols]
        for step_name, step in pipe.steps[:-1]:
            if step_name != "smote":
                X = step.transform(X)
        clf = pipe.steps[-1][1]
        sv = np.asarray(shap.TreeExplainer(clf).shap_values(X))
        base = shap.TreeExplainer(clf).expected_value
        if sv.ndim == 3:                       # Random Forest: keep the attack class
            sv, base = sv[:, :, 1], base[1]
        names = list(pipe.steps[0][1].get_feature_names_out())
        if setup == "S3":
            names = list(pipe.steps[1][1].get_feature_names_out(names))
        tmp = path.with_name(path.stem + "_tmp.npz")
        np.savez_compressed(tmp, shap=sv.astype(np.float32), X=np.asarray(X, dtype=np.float32),
                            base=float(np.ravel(base)[0]), rows=np.array(te), names=np.array(names),
                            proba=clf.predict_proba(X)[:, 1])
        tmp.rename(path)
        print(path.name, "saved", flush=True)

main(int(sys.argv[1]), int(sys.argv[2]))
