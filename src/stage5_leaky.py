"""LEAKY demonstration: XGBoost on S2 PLUS identifier columns. Not a valid performance result."""
import warnings
import numpy as np, pandas as pd, shap
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from config import *
from pipelines import load, make_classifier
from run_test1 import metrics

df, network, folds = load()
ADDR, PORTS = ["SrcAddr", "DstAddr", "SrcMac", "DstMac"], ["Sport", "Dport"]
# three source ports are written as service names; their registered port numbers
SERVICES = {'dircproxy': 57000, 'fido': 60179, 'tfido': 60177}
def port(v):
    return int(v) if str(v).isdigit() else SERVICES[str(v)]
for c in PORTS:
    df[c] = df[c].map(port)
num = [c for c in network if c not in CATEGORICAL] + BIOMETRIC + PORTS
cols = network + BIOMETRIC + PORTS + ADDR
rows, svs, Xs = [], [], []
for f in folds:
    tr, te = f["train"], f["test"]
    pipe = Pipeline([("prep", ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Flgs"]),
         ("id", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ADDR),
         ("num", StandardScaler(), num)], verbose_feature_names_out=False)),
        ("smote", SMOTE(k_neighbors=5, random_state=SEED)), ("clf", make_classifier("XGBoost"))])
    pipe.fit(df.iloc[tr][cols], df.iloc[tr][TARGET])
    proba = pipe.predict_proba(df.iloc[te][cols])[:, 1]
    rows.append({"result_type": "LEAKY", "setup": "S2+identifiers", "classifier": "XGBoost",
                 "repeat": f["repeat"], "fold": f["fold"],
                 **metrics(df.iloc[te][TARGET].to_numpy(), proba, df.iloc[te][CATEGORY].to_numpy())})
    if f["repeat"] == 1:
        X = pd.DataFrame(pipe[0].transform(df.iloc[te][cols]), columns=pipe[0].get_feature_names_out())
        svs.append(pd.DataFrame(shap.TreeExplainer(pipe[-1]).shap_values(X), columns=X.columns))
out = pd.DataFrame(rows); out.to_csv(RESULTS / "leaky_results.csv", index=False)
top = pd.concat(svs).fillna(0).abs().mean().sort_values(ascending=False).head(10)
pd.DataFrame({"result_type": "LEAKY", "feature": top.index, "mean_abs_shap": top.values}).to_csv(
    RESULTS / "leaky_top10_shap.csv", index=False)
print(out[["mcc", "attack_recall", "f1_attack", "pr_auc", "false_alarm_rate", "accuracy"]].agg(["mean", "std"]).round(4).to_string())
print(top.round(3).to_string())
