"""Stage 2 unit tests and leakage checks. Run: python test_consistency.py"""
import numpy as np
from sklearn.metrics import matthews_corrcoef
from consistency import ConsistencyFeatureGenerator as CFG
from config import BIOMETRIC, TARGET
from pipelines import load, make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(600, 14)); y = (rng.random(600) < 0.15).astype(int)

for mode in ("N", "NB"):
    g = CFG(mode)
    train_out = g.fit_transform(X, y)
    assert train_out.shape == (600, 24)
    assert np.allclose(train_out[:, -2], train_out[:, 14:22].mean(1))
    assert np.allclose(train_out[:, -1], train_out[:, 14:22].max(1))
    # normal training rows are out-of-fold, attack rows use the full models
    again = g.transform(X)
    assert again[y == 0, -2].mean() < train_out[y == 0, -2].mean()
    assert np.allclose(again[y == 1], train_out[y == 1])
    # attack rows never influence the regressors or sigma
    X2 = X.copy(); X2[y == 1] = 1000 * rng.normal(size=(int((y == 1).sum()), 14))
    g2 = CFG(mode).fit(X2, y)
    assert np.allclose(g.sigma_, g2.sigma_)
    assert np.allclose(g.predict_biometrics(X), g2.predict_biometrics(X))
    print(f"mode {mode}: unit tests passed")

df, network, folds = load()
tr, te = np.array(folds[0]["train"]), np.array(folds[0]["test"])
assert not set(tr) & set(te)
cols = network + BIOMETRIC

# test rows never reach fit: record what the generator receives inside the pipeline
seen = []
class Spy(CFG):
    def fit_transform(self, X, y):
        seen.append(len(X)); return super().fit_transform(X, y)
pipe = make_pipeline("S3", "XGBoost", network)
pipe.steps[1] = ("consistency", Spy("N"))
pipe.fit(df.iloc[tr][cols], df.iloc[tr][TARGET]); pipe.predict(df.iloc[te][cols])
assert seen == [len(tr)]
print("generator was fitted on training rows only:", seen[0], "rows")

# shuffled-label self-check from the implementation guide
shuffled = rng.permutation(df.iloc[tr][TARGET].to_numpy())
pipe = make_pipeline("S3", "XGBoost", network).fit(df.iloc[tr][cols], shuffled)
mcc = matthews_corrcoef(df.iloc[te][TARGET], pipe.predict(df.iloc[te][cols]))
print(f"shuffled-label MCC on test fold: {mcc:.4f}")
assert abs(mcc) < 0.05, "possible leakage"

# save the two figures quoted in the report
import json
from config import RESULTS
(RESULTS / "extra_checks.json").write_text(json.dumps({
    "shuffled_label_mcc": round(float(mcc), 4),
    "identical_biometrics_share": round(float((df[BIOMETRIC] == df[BIOMETRIC].shift()).all(axis=1).mean()), 4)}, indent=2))
