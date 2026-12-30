"""Summaries and corrected t-tests for the matched-residual check (all four classifiers)."""
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from config import RESULTS

m = pd.concat(pd.read_csv(p) for p in (RESULTS / "matched_runs").glob("*.csv"))
assert len(m) == 200 and not m.duplicated(["setup", "classifier", "repeat", "fold"]).any()
m = m.sort_values(["setup", "classifier", "repeat", "fold"])
m.to_csv(RESULTS / "matched_per_fold.csv", index=False)
cols = ["mcc", "f1_attack", "attack_recall", "false_alarm_rate", "pr_auc", "recall_spoofing", "recall_alteration"]
m.groupby(["setup", "classifier"])[cols].agg(["mean", "std"]).round(4).to_csv(RESULTS / "matched_summary.csv")
main = pd.read_csv(RESULTS / "test1_per_fold.csv")

def get(setup, clf, metric):
    t = m if setup in ("S3", "S4") else main          # S1 and S2 have no residuals
    return t[(t.setup == setup) & (t.classifier == clf)].sort_values(["repeat", "fold"])[metric].to_numpy()

rows = []
for metric in ("mcc", "f1_attack"):
    for clf in ("XGBoost", "RandomForest", "SVM_RBF", "LogisticRegression"):
        for a, b in (("S3", "S1"), ("S3", "S2"), ("S4", "S3"), ("S4", "S2")):
            d = get(a, clf, metric) - get(b, clf, metric)
            k = len(d); se = np.sqrt((1 / k + 0.25) * d.var(ddof=1)); tv = d.mean() / se
            h = stats.t.ppf(0.975, k - 1) * se
            rows.append({"metric": metric, "classifier": clf, "comparison": f"{a} vs {b}", "mean_difference": d.mean(),
                         "ci95_low": d.mean() - h, "ci95_high": d.mean() + h, "t": tv, "p_raw": 2 * stats.t.sf(abs(tv), k - 1)})
out = pd.DataFrame(rows)
rej, ph, _, _ = multipletests(out.p_raw, alpha=0.05, method="holm")
out["p_holm"] = ph; out["decision_at_0.05"] = np.where(rej, "significant", "not significant")
out.to_csv(RESULTS / "matched_statistical_tests.csv", index=False)
print(m.groupby(["setup", "classifier"])[cols].mean().round(3).to_string())
print(out[out.metric == "mcc"].round(4).to_string(index=False))
print(out[out.metric == "f1_attack"][["classifier", "comparison", "mean_difference", "p_holm", "decision_at_0.05"]].round(4).to_string(index=False))
