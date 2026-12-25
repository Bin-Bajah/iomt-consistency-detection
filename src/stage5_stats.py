"""Corrected resampled t-tests (Nadeau & Bengio, 2003) with Holm correction."""
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from config import RESULTS

t = pd.read_csv(RESULTS / "test1_per_fold.csv").sort_values(["repeat", "fold"])
TEST_TRAIN = 1 / 4          # 5-fold: test size / training size
rows = []
for metric in ("mcc", "f1_attack"):
    for clf in ("XGBoost", "RandomForest"):
        for a, b in (("S3", "S1"), ("S3", "S2"), ("S4", "S3")):
            x = t[(t.setup == a) & (t.classifier == clf)][metric].to_numpy()
            y = t[(t.setup == b) & (t.classifier == clf)][metric].to_numpy()
            d, k = x - y, len(x)
            se = np.sqrt((1 / k + TEST_TRAIN) * d.var(ddof=1))
            tval = d.mean() / se
            half = stats.t.ppf(0.975, k - 1) * se
            rows.append({"metric": metric, "classifier": clf, "comparison": f"{a} vs {b}", "k": k,
                         "mean_difference": d.mean(), "ci95_low": d.mean() - half, "ci95_high": d.mean() + half,
                         "t": tval, "p_raw": 2 * stats.t.sf(abs(tval), k - 1)})
out = pd.DataFrame(rows)
reject, p_holm, _, _ = multipletests(out.p_raw, alpha=0.05, method="holm")   # all 12 tests together
out["p_holm"] = p_holm
out["decision_at_0.05"] = np.where(reject, "significant", "not significant")
out.to_csv(RESULTS / "statistical_tests.csv", index=False)
print(out.round(4).to_string(index=False))
