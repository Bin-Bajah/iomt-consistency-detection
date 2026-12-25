"""SHAP figures, modality contribution, local explanations and per-attack recall."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, seaborn as sns, shap
from config import *
from pipelines import load

df, network, _ = load()
OUT = RESULTS / "shap"; OUT.mkdir(exist_ok=True)
category = df[CATEGORY].to_numpy()

def combine(name, setup):
    parts = [np.load(RESULTS / "shap_values" / f"{name}_{setup}_f{i}.npz") for i in range(1, 6)]
    per = [[str(n) for n in p["names"]] for p in parts]
    # folds can differ in rare Flgs categories: align by name, an absent column contributes 0
    names = sorted(set().union(*per), key=lambda n: (group(n) == "consistency", n in BIOMETRIC,
                                                    not n.startswith("Flgs"), max(x.index(n) for x in per if n in x), n))
    def align(key):
        return np.vstack([pd.DataFrame(p[key], columns=c).reindex(columns=names, fill_value=0).to_numpy()
                          for p, c in zip(parts, per)])
    sv = align("shap"); rows = np.concatenate([p["rows"] for p in parts])
    proba = np.concatenate([p["proba"] for p in parts])
    base = np.concatenate([np.full(len(p["rows"]), p["base"]) for p in parts])
    # original (unscaled) values for display; residual columns are already meaningful
    X = pd.DataFrame(align("X"), columns=names)
    for c in names:
        if c in df.columns:
            X[c] = df[c].to_numpy()[rows]
    return sv, X, rows, proba, base, names

def group(n):
    return "consistency" if n.startswith("r_") else "biometric" if n in BIOMETRIC else "network"

contrib = []
for name in ("XGBoost", "RandomForest"):
    for setup in ("S3", "S2"):
        sv, X, rows, proba, base, names = combine(name, setup)
        assert len(rows) == len(df) and len(set(rows)) == len(df)
        tag = f"{name}_{setup}"
        shap.summary_plot(sv, X, max_display=20, show=False)
        plt.title(f"SHAP summary: {name}, {setup}"); plt.tight_layout()
        plt.savefig(OUT / f"beeswarm_{tag}.png", dpi=200); plt.close("all")
        imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(0),
                            "group": [group(n) for n in names]}).sort_values("mean_abs_shap", ascending=False)
        imp.to_csv(OUT / f"importance_{tag}.csv", index=False)
        plt.figure(figsize=(8, 7)); sns.barplot(data=imp.head(20), x="mean_abs_shap", y="feature", hue="group", dodge=False)
        plt.title(f"Top 20 features: {name}, {setup}"); plt.tight_layout()
        plt.savefig(OUT / f"top20_{tag}.png", dpi=200); plt.close("all")
        for subset in ("All records", "Spoofing", "Data Alteration"):
            mask = np.ones(len(rows), bool) if subset == "All records" else category[rows] == subset
            m = np.abs(sv[mask]).mean(0)
            for g in ("network", "biometric", "consistency"):
                share = m[[group(n) == g for n in names]].sum() / m.sum()
                contrib.append({"model": name, "setup": setup, "records": subset, "modality": g, "share": share})
        if tag == "XGBoost_S3":
            for attack in ("Data Alteration", "Spoofing"):
                ok = np.where((category[rows] == attack) & (proba >= 0.5))[0]
                i = ok[np.argsort(proba[ok])[len(ok) // 2]]      # a typical (median) detection
                shap.plots.waterfall(shap.Explanation(sv[i], base[i], X.iloc[i].to_numpy(), feature_names=names),
                                     max_display=15, show=False)
                plt.title(f"{attack}: record {rows[i]}, attack probability {proba[i]:.3f}")
                plt.gcf().set_size_inches(10, 7); plt.tight_layout()
                plt.savefig(OUT / f"waterfall_{attack.replace(' ', '_')}.png", dpi=200, bbox_inches="tight"); plt.close("all")

c = pd.DataFrame(contrib); c.to_csv(OUT / "modality_contribution.csv", index=False)
g = sns.catplot(data=c[c.setup == "S3"], kind="bar", x="records", y="share", hue="modality", col="model")
g.figure.suptitle("Share of total mean |SHAP| by modality (S3)", y=1.03)
g.savefig(OUT / "modality_contribution_S3.png", dpi=200); plt.close("all")

t = pd.read_csv(RESULTS / "test1_per_fold.csv")
t.groupby(["setup", "classifier"])[["recall_spoofing", "recall_alteration"]].agg(["mean", "std"]).round(4).to_csv(RESULTS / "per_attack_recall.csv")
print(c.pivot_table(index=["model", "setup", "records"], columns="modality", values="share").round(3).to_string())
