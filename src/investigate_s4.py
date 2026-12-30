"""Why S4 behaves as it does: residuals of training rows against test rows, and false alarms on each.
Uses the main pipeline (the guide's residual method) with XGBoost on the 25 saved folds."""
import warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from config import *
from pipelines import load, make_pipeline
warnings.filterwarnings("ignore", category=FutureWarning)

df, network, folds = load()
y, cat = df[TARGET].to_numpy(), df[CATEGORY].to_numpy()
cols = network + BIOMETRIC
names = [f"r_{b}" for b in BIOMETRIC] + ["r_mean", "r_max"]
rows, per = [], []
for f in folds:
    tr, te = np.array(f["train"]), np.array(f["test"])
    for setup in ("S3", "S4"):
        pipe = make_pipeline(setup, "XGBoost", network)
        prep, gen, smote, clf = (s for _, s in pipe.steps)
        Xtr = gen.fit_transform(prep.fit_transform(df.iloc[tr][cols]), y[tr])
        Xte = gen.transform(prep.transform(df.iloc[te][cols]))
        clf.fit(*smote.fit_resample(Xtr, y[tr]))
        ntr, nte = y[tr] == 0, y[te] == 0
        R_tr, R_te = Xtr[:, -10:], Xte[:, -10:]
        key = {"setup": setup, "repeat": f["repeat"], "fold": f["fold"]}
        for label, block in (("normal train", R_tr[ntr]), ("normal test", R_te[nte]),
                             ("attack train", R_tr[~ntr]), ("attack test", R_te[~nte])):
            for j, n in enumerate(names):
                per.append({**key, "rows": label, "feature": n, "median": np.median(block[:, j]),
                            "mean": block[:, j].mean()})
        rows.append({**key,
                     "false_alarm_rate_normal_train": float((clf.predict_proba(Xtr[ntr])[:, 1] >= .5).mean()),
                     "false_alarm_rate_normal_test": float((clf.predict_proba(Xte[nte])[:, 1] >= .5).mean()),
                     "auc_train_vs_test_normal_r_mean": roc_auc_score(
                         np.r_[np.zeros(ntr.sum()), np.ones(nte.sum())],
                         np.r_[R_tr[ntr, 8], R_te[nte, 8]])})
    print(f["repeat"], f["fold"], flush=True)
a = pd.DataFrame(rows); a.to_csv(RESULTS / "s4_false_alarms.csv", index=False)
b = pd.DataFrame(per); b.to_csv(RESULTS / "s4_residuals_train_vs_test.csv", index=False)
print(a.groupby("setup").mean().T)
print(b.groupby(["setup", "feature", "rows"], sort=False)[["median", "mean"]].mean().round(3).to_string())
