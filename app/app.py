"""Streamlit application. Run from the project folder:  streamlit run app/app.py"""
import io, json, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.model_selection import train_test_split

from config import *
from consistency import ConsistencyFeatureGenerator
from pipelines import load, make_pipeline, SETUPS, CLASSIFIERS
from run_test1 import metrics

st.set_page_config(page_title="IoMT attack detection", layout="wide")

if not RAW_CSV.exists():
    st.error(f"Put the dataset file here first: {RAW_CSV}")
    st.stop()
if not CLEAN_CSV.exists():
    with st.spinner("Preparing the data (first run only)..."):
        subprocess.run([sys.executable, str(ROOT / "src" / "stage1_prepare.py")], check=True)


@st.cache_data
def data():
    return load()


@st.cache_data
def csv(name):
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


def show(name, caption=None):
    table = csv(name)
    if table is None:
        st.info(f"{name} has not been produced yet.")
    else:
        if caption:
            st.caption(caption)
        st.dataframe(table, hide_index=True, width="stretch")


def image(path):
    if (RESULTS / path).exists():
        st.image(str(RESULTS / path))
    else:
        st.info(f"{path} has not been produced yet.")


def columns_for(setup, network):
    return network + ([] if setup == "S1" else BIOMETRIC)


df, network, folds = data()
page = st.sidebar.radio("Module", [
    "1. Dataset exploration", "2. Experimental configuration", "3. Model evaluation",
    "4. Consistency analysis", "5. Explainability (SHAP)", "6. Statistical analysis",
    "7. Literature comparison", "8. New record prediction", "9. Export results"])
st.session_state.setdefault("cfg", {"test": "Test 1: repeated cross-validation", "setup": "S3",
                                    "classifier": "All classifiers", "seed": 1})
cfg = st.session_state.cfg
st.title(page[3:])

if page.startswith("1"):
    report = json.loads((RESULTS / "data_inspection.json").read_text())
    counts = df[CATEGORY].value_counts()
    a, b, c, d = st.columns(4)
    a.metric("Total records", len(df))
    b.metric("Normal", int(counts["normal"]))
    c.metric("Spoofing", int(counts["Spoofing"]))
    d.metric("Data Alteration", int(counts["Data Alteration"]))
    st.bar_chart(counts)
    st.write("**Identifier columns removed:**", ", ".join(IDENTIFIERS))
    st.write("**Constant columns removed:**", ", ".join(report["constant_network_columns_dropped"]))
    st.write(f"**Duplicates found:** {report['duplicates_removed_after_identifier_removal']}"
             f" (conflicting: {report['conflicting_duplicate_rows']})")
    st.dataframe(df.head(20), hide_index=True)

elif page.startswith("2"):
    tests = ["Test 1: repeated cross-validation", "Test 2: hold-out 80:20", "Test 2: hold-out 70:30"]
    cfg["test"] = st.selectbox("Experiment", tests, index=tests.index(cfg["test"]))
    cfg["setup"] = st.selectbox("Feature setup", list(SETUPS), index=list(SETUPS).index(cfg["setup"]))
    options = ["All classifiers"] + CLASSIFIERS
    cfg["classifier"] = st.selectbox("Classifier", options, index=options.index(cfg["classifier"]))
    cfg["seed"] = st.number_input("Random seed (hold-out runs)", 1, 1000, cfg["seed"])
    st.success("Saved. Open module 3 to see or run this experiment.")

elif page.startswith("3"):
    st.write(f"**{cfg['test']}**, setup **{cfg['setup']}**, **{cfg['classifier']}**")
    names = CLASSIFIERS if cfg["classifier"] == "All classifiers" else [cfg["classifier"]]
    test1 = cfg["test"].startswith("Test 1")
    saved, live = st.tabs(["Saved results", "Run a small experiment"])
    with saved:
        table = csv("test1_per_fold.csv" if test1 else "test2_results.csv")
        if table is None:
            st.info("Results have not been produced yet.")
        else:
            table = table[(table.setup == cfg["setup"]) & table.classifier.isin(names)]
            if not test1:
                table = table[table.split == cfg["test"].split()[-1]]
            if table.empty:
                st.info("Test 2 was run for S2 and S3 with XGBoost, RandomForest and SVM_RBF only.")
            else:
                cols = ["mcc", "f1_attack", "attack_recall", "normal_recall", "false_alarm_rate", "precision",
                        "f1_macro", "pr_auc", "roc_auc", "accuracy", "recall_spoofing", "recall_alteration"]
                st.subheader("Mean of all metrics")
                st.dataframe(table.groupby("classifier")[cols].mean().round(4))
                st.subheader("Standard deviation")
                st.dataframe(table.groupby("classifier")[cols].std().round(4))
                st.bar_chart(table.groupby("classifier")[["mcc", "f1_attack", "attack_recall"]].mean(), stack=False)
                st.subheader("Per-attack recall")
                st.bar_chart(table.groupby("classifier")[["recall_spoofing", "recall_alteration"]].mean(), stack=False)
                st.subheader("Confusion matrices (summed over runs)")
                for name, row in table.groupby("classifier")[["tn", "fp", "fn", "tp"]].sum().iterrows():
                    st.write(name)
                    st.table(pd.DataFrame([[row.tn, row.fp], [row.fn, row.tp]],
                                          index=["actual normal", "actual attack"],
                                          columns=["predicted normal", "predicted attack"]))
        st.subheader("Training and inference time")
        show("timing_summary.csv", "One CPU thread, 10 repeats, on the machine described in environment.json")
    with live:
        st.caption("Runs one split now. SVM takes a few minutes. These numbers are not the reported results.")
        if test1:
            index = st.number_input("Saved fold (1 to 25)", 1, 25, 1) - 1
            tr, te = folds[index]["train"], folds[index]["test"]
        else:
            size = 0.2 if cfg["test"].endswith("80:20") else 0.3
            tr, te = train_test_split(range(len(df)), test_size=size, stratify=df[TARGET],
                                      random_state=cfg["seed"])
        if st.button("Run"):
            cols, rows = columns_for(cfg["setup"], network), []
            for name in names:
                with st.spinner(name):
                    pipe = make_pipeline(cfg["setup"], name, network).fit(df.iloc[tr][cols], df.iloc[tr][TARGET])
                    proba = pipe.predict_proba(df.iloc[te][cols])[:, 1]
                    rows.append({"classifier": name, **metrics(df.iloc[te][TARGET].to_numpy(), proba,
                                                              df.iloc[te][CATEGORY].to_numpy())})
            st.dataframe(pd.DataFrame(rows), hide_index=True)

elif page.startswith("4"):
    for mode in ("CF-N", "CF-NB"):
        st.subheader(f"Residual distributions, {mode}")
        image(f"residuals_{mode}.png")
    show("regressor_r2_summary.csv", "R² of each regressor on normal test records")
    show("residual_distribution_summary.csv")

elif page.startswith("5"):
    model = st.selectbox("Model", ["XGBoost", "RandomForest"])
    setup = st.selectbox("Setup", ["S3", "S2"])
    for kind in ("beeswarm", "top20"):
        image(f"shap/{kind}_{model}_{setup}.png")
    st.subheader("Modality contribution")
    image("shap/modality_contribution_S3.png")
    show("shap/modality_contribution.csv")
    st.subheader("Explain one test record (XGBoost, S3, first fold)")

    @st.cache_resource
    def explainer_model():
        cols = columns_for("S3", network)
        tr = folds[0]["train"]
        pipe = make_pipeline("S3", "XGBoost", network).fit(df.iloc[tr][cols], df.iloc[tr][TARGET])
        return pipe, shap.TreeExplainer(pipe[-1])

    kind = st.selectbox("Show records of type", ["Data Alteration", "Spoofing", "normal"])
    test_rows = [i for i in folds[0]["test"] if df[CATEGORY].iat[i] == kind]
    row = st.selectbox("Record number", test_rows)
    if st.button("Explain"):
        pipe, explainer = explainer_model()
        X = df.iloc[[row]][columns_for("S3", network)]
        proba = pipe.predict_proba(X)[0, 1]
        Z = pipe[1].transform(pipe[0].transform(X))
        names = list(pipe[1].get_feature_names_out(pipe[0].get_feature_names_out()))
        shown = [df[n].iat[row] if n in df.columns else Z[0, k] for k, n in enumerate(names)]
        st.write(f"Attack probability: **{proba:.3f}**")
        shap.plots.waterfall(shap.Explanation(explainer.shap_values(Z)[0], explainer.expected_value,
                                              np.array(shown, dtype=float), feature_names=names),
                             max_display=15, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)

elif page.startswith("6"):
    st.write("Corrected resampled t-test (Nadeau and Bengio, 2003) with Holm correction, α = 0.05.")
    table = csv("statistical_tests.csv")
    if table is None:
        st.info("The statistical tests have not been run yet.")
    else:
        for col in ("mean_difference", "ci95_low", "ci95_high", "t", "p_raw", "p_holm"):
            table[col] = table[col].map(lambda v: f"{v:.2e}" if 0 < abs(v) < 0.001 else f"{v:.4f}")
        st.dataframe(table, hide_index=True, width="stretch")

elif page.startswith("7"):
    st.subheader("Our fair results (Test 1, mean over 25 folds)")
    runs = csv("test1_per_fold.csv")
    fair = runs.groupby(["setup", "classifier"])[["accuracy", "mcc", "attack_recall", "precision", "f1_attack"]].mean()
    st.dataframe(fair.round(4))
    st.subheader("Gopinath et al. (2025), a preprint")
    show("reference_gopinath.csv", "The study does not say whether precision, recall and F1 are weighted or "
         "attack-class values, so compare mainly on accuracy. MCC and attack recall are better measures.")
    st.subheader("Other WUSTL-EHMS-2020 studies")
    show("literature.csv", "Protocols differ, so these values are not directly comparable.")
    st.subheader("⚠️ LEAKY identifier demonstration")
    st.error("LEAKY: identifier columns were used as inputs. These are NOT real performance results.")
    show("leaky_results.csv")
    show("leaky_top10_shap.csv")

elif page.startswith("8"):
    st.write("Best Test 1 model (XGBoost, S2), retrained on all cleaned data. For prediction only.")

    @st.cache_resource(show_spinner="Training the prediction model...")
    def final_model():
        cols = columns_for("S2", network)
        model = make_pipeline("S2", "XGBoost", network).fit(df[cols], df[TARGET])
        prep = make_pipeline("S3", "Dummy", network)[0]          # only to compute r_max
        gen = ConsistencyFeatureGenerator("N").fit(prep.fit_transform(df[cols]), df[TARGET])
        return model, prep, gen

    cols = columns_for("S2", network)
    st.download_button("Download a sample input file", df[cols].head(10).to_csv(index=False), "sample_input.csv")
    upload = st.file_uploader("Upload a CSV with the network and biometric columns", type="csv")
    if upload is not None:
        new = pd.read_csv(upload)
        missing = [c for c in cols if c not in new.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        elif new.empty or new[cols].isna().any().any():
            st.error("The file is empty or has blank values in the required columns.")
        else:
            X = new[cols].copy()
            X["Flgs"] = X["Flgs"].astype(str).str.strip()
            model, prep, gen = final_model()
            proba = model.predict_proba(X)[:, 1]
            out = pd.DataFrame({"record": range(1, len(X) + 1),
                                "prediction": np.where(proba >= 0.5, "attack", "normal"),
                                "attack_probability": proba.round(4),
                                "r_max": gen.residuals(prep.transform(X)).max(axis=1).round(3)})
            st.dataframe(out, hide_index=True)
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")

else:
    files = [p for p in RESULTS.rglob("*") if p.suffix in (".csv", ".png", ".json", ".md")
             and not {"test1_runs", "test2_runs"} & set(p.parts)]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for p in files:
            z.write(p, p.relative_to(RESULTS))
    st.download_button("Download all tables and charts (ZIP)", buffer.getvalue(), "iomt_results.zip")
    for p in sorted(files):
        st.write("-", p.relative_to(RESULTS).as_posix())
