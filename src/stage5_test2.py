"""Test 2: repeated stratified hold-out, seeds 1-30. Resumable.
Usage: python stage5_test2.py <shard> <number_of_shards>"""
import sys, warnings
import pandas as pd
from sklearn.model_selection import train_test_split
from config import *
from pipelines import load, make_pipeline
from run_test1 import metrics

def main(shard, n):
    df, network, _ = load()
    out = RESULTS / "test2_runs"; out.mkdir(exist_ok=True)
    y, cat = df[TARGET].to_numpy(), df[CATEGORY].to_numpy()
    cols = network + BIOMETRIC
    jobs = [(t, s, st, c) for t in (0.2, 0.3) for s in range(1, 31)
            for st in ("S2", "S3") for c in ("XGBoost", "RandomForest", "SVM_RBF")]
    # alternate by (split, seed) so both processes get a similar mix
    for i, (test, seed, setup, clf) in enumerate(jobs):
        if (i // 6) % n != shard:
            continue
        label = f"{int(round((1 - test) * 100))}:{int(round(test * 100))}"
        path = out / f"{int(test*100)}_{seed}_{setup}_{clf}.csv"
        if path.exists():
            continue
        tr, te = train_test_split(range(len(df)), test_size=test, stratify=y, random_state=seed)
        pipe = make_pipeline(setup, clf, network).fit(df.iloc[tr][cols], y[tr])
        proba = pipe.predict_proba(df.iloc[te][cols])[:, 1]
        pd.DataFrame([{"split": label, "seed": seed, "setup": setup, "classifier": clf,
                       **metrics(y[te], proba, cat[te])}]).to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").rename(path)
        print(path.name, flush=True)

main(int(sys.argv[1]), int(sys.argv[2]))
