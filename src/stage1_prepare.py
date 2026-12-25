"""Stage 1: inspect, clean and create the saved folds."""
import hashlib, json
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from config import *

RESULTS.mkdir(exist_ok=True)
df = pd.read_csv(RAW_CSV)
assert set(df.columns) == set(IDENTIFIERS + NETWORK + BIOMETRIC + [TARGET, CATEGORY]), "column mismatch"
for c in CATEGORICAL:
    df[c] = df[c].str.strip()

rep = {"sha256": hashlib.sha256(RAW_CSV.read_bytes()).hexdigest(),
       "rows_raw": len(df), "columns": df.shape[1],
       "missing_values": int(df.isna().sum().sum()),
       "infinite_values": int(np.isinf(df.select_dtypes("number")).sum().sum()),
       "exact_duplicate_rows_raw": int(df.duplicated().sum()),
       "non_numeric_Sport": df.loc[pd.to_numeric(df["Sport"], errors="coerce").isna(), "Sport"].value_counts().to_dict(),
       "biometric_zero_readings": {c: int((df[c] == 0).sum()) for c in BIOMETRIC},
       "negative_ST": int((df["ST"] < 0).sum())}

constant = [c for c in NETWORK if df[c].nunique() == 1]
rep["constant_network_columns_dropped"] = constant
network = [c for c in NETWORK if c not in constant]
inputs = network + BIOMETRIC

keys = inputs + [TARGET]
dup = df.duplicated(subset=keys)
conflict = df.groupby(inputs, dropna=False)[TARGET].transform("nunique") > 1
rep["duplicates_removed_after_identifier_removal"] = int(dup.sum())
rep["duplicates_removed_by_category"] = df.loc[dup, CATEGORY].value_counts().to_dict()
rep["conflicting_duplicate_rows"] = int(conflict.sum())
clean = df.loc[~dup].copy()
clean.insert(0, "row_id", clean.index)
clean = clean.reset_index(drop=True)
rep["rows_final"] = len(clean)
rep["class_distribution_final"] = clean[CATEGORY].value_counts().to_dict()
rep["network_columns_used"] = network

if not CLEAN_CSV.exists():
    clean.to_csv(CLEAN_CSV, index=False)
if not FOLDS.exists():
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    folds = [{"repeat": i // 5 + 1, "fold": i % 5 + 1, "train": tr.tolist(), "test": te.tolist()}
             for i, (tr, te) in enumerate(cv.split(clean, clean[TARGET]))]
    FOLDS.write_text(json.dumps(folds))
report_path = RESULTS / "data_inspection.json"
if report_path.exists():
    old = json.loads(report_path.read_text())
    rep.update({k: old[k] for k in ("source", "download_date") if k in old})
(RESULTS / "data_inspection.json").write_text(json.dumps(rep, indent=2))
print(json.dumps(rep, indent=2))
folds = json.loads(FOLDS.read_text())
print("folds:", len(folds), "test sizes:", sorted({len(f["test"]) for f in folds}))

# Extra checks that affect how results should be interpreted
print(pd.crosstab(df["SrcMac"], df[CATEGORY]))
print(pd.crosstab(df["Flgs"], df[CATEGORY]))
print(df.groupby(CATEGORY)["Packet_num"].agg(["min", "max", "count"]))
run = (df[CATEGORY] != df[CATEGORY].shift()).cumsum()
print("contiguous class blocks in capture order:", run.nunique())
print(df.groupby(CATEGORY)[BIOMETRIC].mean().T.round(2))
# how often a row's biometrics equal the previous row's
print("biometrics identical to previous row:", round(float((df[BIOMETRIC] == df[BIOMETRIC].shift()).all(axis=1).mean()), 3))
