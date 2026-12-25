"""Network-biometric consistency features (Objective 1)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.utils.validation import check_is_fitted
from config import SEED, BIOMETRIC

N_BIO = len(BIOMETRIC)


class ConsistencyFeatureGenerator(TransformerMixin, BaseEstimator):
    """Append r_1..r_8, r_mean and r_max. The last 8 input columns must be biometrics.

    mode="N":  each regressor sees the network features only (CF-N, proposed).
    mode="NB": it also sees the other seven biometrics (CF-NB, ablation).
    fit_transform (training data) uses out-of-fold predictions for normal rows.
    transform (unseen data) uses regressors fitted on all normal training rows.
    """

    def __init__(self, mode="N"):
        self.mode = mode

    def _inputs(self, X, j):
        n_net = X.shape[1] - N_BIO
        if self.mode == "N":
            return X[:, :n_net]
        return np.delete(X, n_net + j, axis=1)

    @staticmethod
    def _regressor():
        # early_stopping is off so every fit uses exactly 200 iterations
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_depth=6,
                                             early_stopping=False, random_state=SEED)

    def _fit(self, X, y):
        if self.mode not in ("N", "NB"):
            raise ValueError("mode must be 'N' or 'NB'")
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        normal = y == 0
        Xn = X[normal]
        cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
        self.models_, oof = [], np.empty((len(Xn), N_BIO))
        for j in range(N_BIO):
            A, b = self._inputs(Xn, j), Xn[:, X.shape[1] - N_BIO + j]
            oof[:, j] = b - cross_val_predict(self._regressor(), A, b, cv=cv)
            self.models_.append(self._regressor().fit(A, b))
        sigma = oof.std(axis=0)
        self.sigma_ = np.where(sigma > 0, sigma, 1.0)
        self.n_features_in_ = X.shape[1]
        return X, normal, np.abs(oof) / self.sigma_

    def fit(self, X, y):
        self._fit(X, y)
        return self

    def predict_biometrics(self, X):
        check_is_fitted(self, "models_")
        X = np.asarray(X, dtype=float)
        return np.column_stack([m.predict(self._inputs(X, j)) for j, m in enumerate(self.models_)])

    def residuals(self, X):
        X = np.asarray(X, dtype=float)
        return np.abs(X[:, -N_BIO:] - self.predict_biometrics(X)) / self.sigma_

    @staticmethod
    def _join(X, r):
        return np.hstack([X, r, r.mean(axis=1, keepdims=True), r.max(axis=1, keepdims=True)])

    def transform(self, X):
        check_is_fitted(self, "models_")
        X = np.asarray(X, dtype=float)
        return self._join(X, self.residuals(X))

    def fit_transform(self, X, y):
        X, normal, r_normal = self._fit(X, y)
        r = np.empty((len(X), N_BIO))
        r[normal] = r_normal
        if (~normal).any():
            r[~normal] = self.residuals(X[~normal])
        return self._join(X, r)

    def get_feature_names_out(self, input_features=None):
        names = [f"r_{b}" for b in BIOMETRIC] + ["r_mean", "r_max"]
        return np.array(list(input_features) + names, dtype=object)
