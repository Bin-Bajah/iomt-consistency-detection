"""Added check, not part of the main experiment.
In the main pipeline, normal training rows get residuals from 3-fold (smaller) models, while attack
training rows and all test rows get residuals from models fitted on all normal training rows.
Here EVERY row gets its residual from one of the 3 fold models, so all are computed alike.
Reads data/clean.csv and results/folds.json. Writes results/sensitivity_matched_residuals.csv."""
import sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from config import *
import pipelines
from consistency import ConsistencyFeatureGenerator, N_BIO
from run_test1 import metrics
warnings.filterwarnings("ignore", category=FutureWarning)


class Matched(ConsistencyFeatureGenerator):
    def _fit_folds(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        normal = y == 0
        Xn = X[normal]
        splits = list(KFold(n_splits=3, shuffle=True, random_state=SEED).split(Xn))
        self.fold_models_, oof = [], np.empty((len(Xn), N_BIO))
        for tr, te in splits:
            models = []
            for j in range(N_BIO):
                col = X.shape[1] - N_BIO + j
                m = self._regressor().fit(self._inputs(Xn[tr], j), Xn[tr, col])
                oof[te, j] = Xn[te, col] - m.predict(self._inputs(Xn[te], j))
                models.append(m)
            self.fold_models_.append(models)
        sigma = oof.std(axis=0)
        self.sigma_ = np.where(sigma > 0, sigma, 1.0)
        return X, normal, np.abs(oof) / self.sigma_

    def residuals(self, X):
        X = np.asarray(X, dtype=float)
        pick = np.random.default_rng(SEED).integers(0, 3, len(X))
        pred = np.empty((len(X), N_BIO))
        for k, models in enumerate(self.fold_models_):
            rows = pick == k
            for j, m in enumerate(models):
                pred[rows, j] = m.predict(self._inputs(X[rows], j))
        return np.abs(X[:, -N_BIO:] - pred) / self.sigma_

    def fit(self, X, y):
        self._fit_folds(X, y)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return self._join(X, self.residuals(X))

    def fit_transform(self, X, y):
        X, normal, r_normal = self._fit_folds(X, y)
        r = np.empty((len(X), N_BIO))
        r[normal] = r_normal
        r[~normal] = self.residuals(X[~normal])
        return self._join(X, r)


def one(setup, i):
    df, network, folds = pipelines.load()
    y, cat = df[TARGET].to_numpy(), df[CATEGORY].to_numpy()
    f = folds[i]
    tr, te = np.array(f["train"]), np.array(f["test"])
    cols = network + BIOMETRIC
    pipe = pipelines.make_pipeline(setup, "XGBoost", network)
    pipe.set_params(consistency=Matched(mode=pipelines.SETUPS[setup]))
    pipe.fit(df.iloc[tr][cols], y[tr])
    p = pipe.predict_proba(df.iloc[te][cols])[:, 1]
    return {"setup": setup, "classifier": "XGBoost", "repeat": f["repeat"], "fold": f["fold"], **metrics(y[te], p, cat[te])}


if __name__ == "__main__":
    import sensitivity_matched as me
    rows = Parallel(n_jobs=2, verbose=0)(delayed(me.one)(s, i) for s in ("S3", "S4") for i in range(25))
    pd.DataFrame(rows).to_csv(RESULTS / "sensitivity_matched_residuals.csv", index=False)
    print(pd.DataFrame(rows).groupby("setup")[["mcc", "attack_recall", "false_alarm_rate", "recall_spoofing", "recall_alteration", "pr_auc"]].mean().round(3))
