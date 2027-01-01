"""Compares residuals of training rows and test rows, per fold, under the guide's method.
Writes results/residual_train_test_gap.csv"""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from config import *
import pipelines
from consistency import ConsistencyFeatureGenerator


def one(mode, setup, i):
    df, network, folds = pipelines.load()
    y = df[TARGET].to_numpy()
    f = folds[i]
    tr, te = np.array(f["train"]), np.array(f["test"])
    cols = network + BIOMETRIC
    pre = pipelines.make_pipeline(setup, "XGBoost", network).steps
    first, X_tr, X_te = pre[0][1], df.iloc[tr][cols], df.iloc[te][cols]
    A, B = first.fit_transform(X_tr, y[tr]), first.transform(X_te)
    gen = ConsistencyFeatureGenerator(mode=mode)
    R_tr, R_te = gen.fit_transform(A, y[tr])[:, -10:], gen.transform(B)[:, -10:]
    names = [f"r_{b}" for b in BIOMETRIC] + ["r_mean", "r_max"]
    rows = []
    for split, R, lab in (("train", R_tr, y[tr]), ("test", R_te, y[te])):
        for label, cls in ((0, "normal"), (1, "attack")):
            for j, n in enumerate(names):
                v = R[lab == label, j]
                rows.append({"variant": f"CF-{mode}", "fold_index": i, "split": split, "class": cls,
                             "feature": n, "median": np.median(v), "p95": np.percentile(v, 95), "mean": v.mean()})
    return rows


if __name__ == "__main__":
    import residual_gap as me
    out = Parallel(n_jobs=2)(delayed(me.one)(m, s, i) for m, s in (("N", "S3"), ("NB", "S4")) for i in range(25))
    pd.DataFrame([r for x in out for r in x]).to_csv(RESULTS / "residual_train_test_gap.csv", index=False)
    print("gap done", flush=True)
