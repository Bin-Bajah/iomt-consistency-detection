"""R2 of each regressor and residual distributions (first repetition, test rows only)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, seaborn as sns
from sklearn.metrics import r2_score
from config import *
from pipelines import load, make_pipeline

df, network, folds = load()
cols = network + BIOMETRIC
r2_rows, res_rows = [], []
for mode, setup in (("CF-N", "S3"), ("CF-NB", "S4")):
    for f in folds[:5]:
        tr, te = f["train"], f["test"]
        pipe = make_pipeline(setup, "Dummy", network)
        prep, gen = pipe.steps[0][1], pipe.steps[1][1]
        gen.fit(prep.fit_transform(df.iloc[tr][cols]), df.iloc[tr][TARGET])
        Xte = prep.transform(df.iloc[te][cols])
        pred, res = gen.predict_biometrics(Xte), gen.residuals(Xte)
        normal = df.iloc[te][TARGET].to_numpy() == 0
        for j, b in enumerate(BIOMETRIC):
            r2_rows.append({"variant": mode, "fold": f["fold"], "biometric": b,
                            "r2": r2_score(Xte[normal, -8 + j], pred[normal, j])})
        part = pd.DataFrame(res, columns=[f"r_{b}" for b in BIOMETRIC])
        part["r_mean"], part["r_max"] = res.mean(1), res.max(1)
        part.insert(0, "category", df.iloc[te][CATEGORY].to_numpy())
        part.insert(0, "row", te); part.insert(0, "variant", mode)
        res_rows.append(part)
        print(mode, "fold", f["fold"], "done", flush=True)

r2 = pd.DataFrame(r2_rows)
r2.to_csv(RESULTS / "regressor_r2_per_fold.csv", index=False)
summary = r2.groupby(["variant", "biometric"], sort=False)["r2"].agg(["mean", "std"]).round(4)
summary.to_csv(RESULTS / "regressor_r2_summary.csv")
res = pd.concat(res_rows)
res.to_csv(RESULTS / "residuals_test.csv", index=False)
stats = res.groupby(["variant", "category"])[["r_mean", "r_max"]].describe().T.round(3)
stats.to_csv(RESULTS / "residual_distribution_summary.csv")

order = ["normal", "Spoofing", "Data Alteration"]
for mode in ("CF-N", "CF-NB"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, col in zip(axes, ["r_mean", "r_max"]):
        sns.boxplot(data=res[res.variant == mode], x="category", y=col, order=order, ax=ax, fliersize=1)
        ax.set_yscale("symlog"); ax.set_ylim(bottom=0); ax.set_title(f"{col} ({mode}, test records)"); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(RESULTS / f"residuals_{mode}.png", dpi=200); plt.close(fig)

print(summary.to_string())
print(res.groupby(["variant", "category"])[["r_mean", "r_max"]].median().round(3).to_string())
# How well each score alone ranks attacks above normal (ROC-AUC, descriptive only)
from sklearn.metrics import roc_auc_score
for mode in ("CF-N", "CF-NB"):
    for a in ("Spoofing", "Data Alteration"):
        s = res[(res.variant == mode) & res.category.isin(["normal", a])]
        print(mode, a, {c: round(roc_auc_score(s.category == a, s[c]), 3) for c in ["r_mean", "r_max"]})
