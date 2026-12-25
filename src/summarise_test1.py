"""Combine the Test 1 runs into per-fold, summary and confusion-matrix files."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, seaborn as sns
from config import *
from pipelines import SETUPS, CLASSIFIERS

runs = pd.concat(pd.read_csv(p) for p in (RESULTS / "test1_runs").glob("*.csv"))
runs = runs.sort_values(["setup", "classifier", "repeat", "fold"])
assert len(runs) == 500 and not runs.duplicated(["setup", "classifier", "repeat", "fold"]).any()
runs.to_csv(RESULTS / "test1_per_fold.csv", index=False)
metrics = ["mcc", "f1_attack", "attack_recall", "pr_auc", "precision", "normal_recall",
           "false_alarm_rate", "f1_macro", "accuracy", "roc_auc", "recall_spoofing", "recall_alteration"]
g = runs.groupby(["setup", "classifier"])
summary = g[metrics].agg(["mean", "std"])
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary.to_csv(RESULTS / "test1_summary.csv")
cm = g[["tn", "fp", "fn", "tp"]].sum()
cm.to_csv(RESULTS / "test1_confusion_matrices.csv")

fig, axes = plt.subplots(len(SETUPS), len(CLASSIFIERS), figsize=(17, 13))
for i, s in enumerate(SETUPS):
    for j, c in enumerate(CLASSIFIERS):
        r = cm.loc[(s, c)]
        sns.heatmap([[r.tn, r.fp], [r.fn, r.tp]], annot=True, fmt="d", cbar=False, cmap="Blues",
                    xticklabels=["normal", "attack"], yticklabels=["normal", "attack"], ax=axes[i, j])
        axes[i, j].set(title=f"{s} {c}", xlabel="predicted", ylabel="actual")
fig.tight_layout(); fig.savefig(RESULTS / "confusion_matrices_test1.png", dpi=150)

fig, ax = plt.subplots(figsize=(11, 5))
sns.barplot(data=runs, x="classifier", y="mcc", hue="setup", order=CLASSIFIERS,
            hue_order=list(SETUPS), errorbar="sd", ax=ax)
ax.set_title("Test 1: MCC (mean and standard deviation over 25 folds)")
fig.tight_layout(); fig.savefig(RESULTS / "mcc_test1.png", dpi=200)

cols = ["mcc", "f1_attack", "attack_recall", "false_alarm_rate", "pr_auc", "accuracy",
        "recall_spoofing", "recall_alteration"]
print(g[cols].mean().round(3).to_string())
