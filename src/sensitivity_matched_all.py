"""Added check for the other classifiers: every row's residual computed alike (see sensitivity_matched.py).
XGBoost is rerun too, to confirm it reproduces the earlier check. Resumable.
Usage: python sensitivity_matched_all.py <shard> <number_of_shards>"""
import sys, warnings
import numpy as np, pandas as pd
from config import *
import pipelines
from run_test1 import metrics
from sensitivity_matched import Matched
warnings.filterwarnings("ignore", category=FutureWarning)

OUT = RESULTS / "matched_runs"
NAMES = ["XGBoost", "RandomForest", "LogisticRegression", "SVM_RBF"]


def main(shard, n):
    OUT.mkdir(exist_ok=True)
    df, network, folds = pipelines.load()
    y, cat = df[TARGET].to_numpy(), df[CATEGORY].to_numpy()
    cols = network + BIOMETRIC
    jobs = [(s, i) for i in range(len(folds)) for s in ("S3", "S4")]
    for setup, i in jobs[shard::n]:
        f = folds[i]
        tr, te = np.array(f["train"]), np.array(f["test"])
        todo = [c for c in NAMES if not (OUT / f"{setup}_{c}_{i}.csv").exists()]
        if not todo:
            continue
        # the steps before the classifier are the same for every classifier, so run them once
        pipe = pipelines.make_pipeline(setup, "XGBoost", network)
        prep, smote = pipe.named_steps["prep"], pipe.named_steps["smote"]
        gen = Matched(mode=pipelines.SETUPS[setup])
        Xtr = gen.fit_transform(prep.fit_transform(df.iloc[tr][cols]), y[tr])
        Xte = gen.transform(prep.transform(df.iloc[te][cols]))
        Xs, ys = smote.fit_resample(Xtr, y[tr])
        for name in todo:
            p = pipelines.make_classifier(name).fit(Xs, ys).predict_proba(Xte)[:, 1]
            row = {"setup": setup, "classifier": name, "repeat": f["repeat"], "fold": f["fold"],
                   **metrics(y[te], p, cat[te])}
            pd.DataFrame([row]).to_csv(OUT / f"{setup}_{name}_{i}.csv", index=False)
        print(setup, i, "done", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
