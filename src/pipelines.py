"""Data loading and the single leakage-free pipeline used by every experiment."""
import json
import numpy as np, pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from config import *
from consistency import ConsistencyFeatureGenerator

SETUPS = {"S1": None, "S2": None, "S3": "N", "S4": "NB"}
CLASSIFIERS = ["XGBoost", "RandomForest", "SVM_RBF", "LogisticRegression", "Dummy"]


def load():
    df = pd.read_csv(CLEAN_CSV)
    folds = json.loads(FOLDS.read_text())
    network = json.loads((RESULTS / "data_inspection.json").read_text())["network_columns_used"]
    return df, network, folds


def make_classifier(name):
    return {
        "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                         subsample=0.8, colsample_bytree=0.8,
                                         eval_metric="logloss", random_state=SEED, n_jobs=1),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=300, max_depth=None,
                                                       min_samples_leaf=1, random_state=SEED, n_jobs=1),
        "SVM_RBF": lambda: SVC(C=1.0, gamma="scale", probability=True, random_state=SEED),
        "LogisticRegression": lambda: LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs"),
        "Dummy": lambda: DummyClassifier(strategy="most_frequent"),
    }[name]()


def make_pipeline(setup, classifier, network, memory=None):
    bio = [] if setup == "S1" else BIOMETRIC
    cat = [c for c in network if c in CATEGORICAL]
    num = [c for c in network if c not in CATEGORICAL] + bio
    steps = [("prep", ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
         ("num", StandardScaler(), num)], verbose_feature_names_out=False))]
    if SETUPS[setup]:
        steps.append(("consistency", ConsistencyFeatureGenerator(mode=SETUPS[setup])))
    steps += [("smote", SMOTE(k_neighbors=5, random_state=SEED)),
              ("clf", make_classifier(classifier))]
    return Pipeline(steps, memory=memory)
