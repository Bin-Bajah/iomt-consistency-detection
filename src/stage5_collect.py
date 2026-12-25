"""Combine Test 2 runs and report lowest, highest and mean accuracy, attack recall and MCC."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, seaborn as sns
from config import RESULTS

runs = pd.concat(pd.read_csv(p) for p in (RESULTS / "test2_runs").glob("*.csv"))
assert len(runs) == 360 and not runs.duplicated(["split", "seed", "setup", "classifier"]).any()
runs = runs.sort_values(["split", "setup", "classifier", "seed"])
runs.to_csv(RESULTS / "test2_results.csv", index=False)
s = runs.groupby(["split", "setup", "classifier"])[["accuracy", "attack_recall", "mcc"]].agg(["min", "max", "mean"])
s.columns = ["_".join(c) for c in s.columns]
s.round(4).to_csv(RESULTS / "test2_summary.csv")
g = sns.catplot(data=runs, kind="box", x="classifier", y="mcc", hue="setup", col="split", height=4)
g.savefig(RESULTS / "test2_mcc_variability.png", dpi=200); plt.close("all")
print(s.round(3).to_string())
