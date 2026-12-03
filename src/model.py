"""Step 5: predict which patients will be readmitted, and turn the scores into
a targeting decision.

Questions answered:
  1. Can we rank patients by readmission risk better than chance? (ROC-AUC)
  2. Is a non-linear model worth the extra complexity over logistic regression?
  3. If a follow-up program can only reach some patients, how many should it
     target to maximise net savings?

Design choices (all deliberate):
  * One row per patient (done in SQL), so train and test never share a patient.
  * Stratified 80/20 split with a fixed seed. The test set is used once, at the end.
  * Only information known at discharge is used. The outcome column is never a feature.
  * Race and gender are NOT used as features: a tool that ranks patients for
    extra care should not score people on those attributes.
  * Cost inputs are assumptions, set at the top of the file, and tested for
    sensitivity.
"""
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "readmissions.db"
TABLE_DIR = ROOT / "outputs" / "tables"
CHART_DIR = ROOT / "outputs" / "charts"

SEED = 42

# ASSUMPTIONS (not in the data). Change them to rerun every cost figure.
COST_PER_READMISSION_USD = 15_200   # AHRQ HCUP Statistical Brief #278
COST_PER_INTERVENTION_USD = 500     # e.g. a nurse call, medication review, follow-up visit
EFFECTIVENESS = 0.20                # share of readmissions the program prevents among treated patients

NUMERIC = [
    "age_midpoint", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses", "a1c_tested", "med_changed", "on_diabetes_med",
]
CATEGORICAL = ["diagnosis_group", "department"]

BLUE, GREY, ORANGE = "#2a78d6", "#8a9099", "#d9822b"
INK, MUTED = "#1f2933", "#6b7280"

LABELS = {
    "age_midpoint": "Age", "time_in_hospital": "Length of stay",
    "num_lab_procedures": "Lab procedures", "num_procedures": "Procedures",
    "num_medications": "Medications", "number_outpatient": "Prior outpatient visits",
    "number_emergency": "Prior emergency visits", "number_inpatient": "Prior inpatient stays",
    "number_diagnoses": "Number of diagnoses", "a1c_tested": "HbA1c test done",
    "med_changed": "Medication changed", "on_diabetes_med": "On diabetes medication",
    "diagnosis_group": "Diagnosis group", "department": "Department",
}


def load_features() -> tuple[pd.DataFrame, pd.Series]:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM encounters_clean", conn)
    # "[60-70)" -> 65
    bounds = df["age"].str.extract(r"\[(\d+)-(\d+)\)").astype(float)
    df["age_midpoint"] = (bounds[0] + bounds[1]) / 2
    return df[NUMERIC + CATEGORICAL], df["readmit_30"]


def make_pipeline(model_name: str) -> Pipeline:
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                           sparse_output=False)
    if model_name == "logistic":
        pre = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                                 ("cat", onehot, CATEGORICAL)])
        clf = LogisticRegression(max_iter=2000, C=0.5)
    else:
        pre = ColumnTransformer([("num", "passthrough", NUMERIC),
                                 ("cat", onehot, CATEGORICAL)])
        clf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=250,
            l2_regularization=1.0, random_state=SEED)
    return Pipeline([("prep", pre), ("clf", clf)])


def auc_with_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 500) -> tuple[float, float, float]:
    """ROC-AUC with a 95% bootstrap confidence interval."""
    rng = np.random.default_rng(SEED)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return roc_auc_score(y, p), *np.percentile(aucs, [2.5, 97.5])


def decile_table(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "p": p})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), 10,
                           labels=range(1, 11)).astype(int)
    out = df.groupby("decile").agg(patients=("y", "size"), readmitted=("y", "sum"),
                                   avg_predicted_risk=("p", "mean"))
    out["actual_rate_pct"] = (100 * out["readmitted"] / out["patients"]).round(2)
    out["avg_predicted_risk"] = (100 * out["avg_predicted_risk"]).round(2)
    out["lift"] = (out["actual_rate_pct"] / (100 * y.mean())).round(2)
    out["cumulative_capture_pct"] = (100 * out["readmitted"].cumsum() / y.sum()).round(1)
    return out.reset_index()


def savings_curve(y: np.ndarray, p: np.ndarray, effectiveness: float) -> pd.DataFrame:
    """Net savings per 10,000 patients if the top share of patients (by risk) is treated."""
    order = np.argsort(-p)
    y_sorted = y[order]
    n = len(y)
    rows = []
    for share in np.arange(0.05, 1.0001, 0.05):
        k = int(round(share * n))
        avoided = y_sorted[:k].sum() * effectiveness
        gross = avoided * COST_PER_READMISSION_USD
        spend = k * COST_PER_INTERVENTION_USD
        # Random targeting treats the same number of patients but captures
        # readmissions at the overall rate.
        random_avoided = k * y.mean() * effectiveness
        random_net = random_avoided * COST_PER_READMISSION_USD - spend
        scale = 10_000 / n
        rows.append({
            "effectiveness": effectiveness,
            "share_treated_pct": round(100 * share),
            "patients_treated_per_10k": round(k * scale),
            "readmissions_avoided_per_10k": round(avoided * scale, 1),
            "program_cost_usd_per_10k": round(spend * scale),
            "net_savings_usd_per_10k": round((gross - spend) * scale),
            "random_targeting_net_usd_per_10k": round(random_net * scale),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def style(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=26)
    ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 9),
                textcoords="offset points", fontsize=9.5, color=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c9ced6")
    ax.tick_params(colors=MUTED, labelsize=9.5)
    ax.grid(True, color="#e6e9ee", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(CHART_DIR / name, dpi=150)
    plt.close(fig)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    X, y = load_features()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    y_test_arr = y_test.to_numpy()
    print(f"Train {len(X_train):,} patients, test {len(X_test):,} patients, "
          f"readmission rate {100 * y.mean():.2f}% in both.\n")

    # ---- Fit and compare models ------------------------------------------
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results, fitted, scores = [], {}, {}
    for name in ("logistic", "gradient_boosting"):
        pipe = make_pipeline(name)
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        p = pipe.predict_proba(X_test)[:, 1]
        auc, lo, hi = auc_with_ci(y_test_arr, p)
        fitted[name], scores[name] = pipe, p
        results.append({
            "model": name,
            "cv_auc_mean": round(cv_auc.mean(), 3),
            "cv_auc_std": round(cv_auc.std(), 3),
            "test_auc": round(auc, 3),
            "test_auc_ci_low": round(lo, 3),
            "test_auc_ci_high": round(hi, 3),
            "test_pr_auc": round(average_precision_score(y_test_arr, p), 3),
            "test_brier": round(brier_score_loss(y_test_arr, p), 4),
        })
    # Reference: always predicting the base rate has Brier = p(1-p) and AUC 0.5.
    base_brier = y_test_arr.mean() * (1 - y_test_arr.mean())
    comparison = pd.DataFrame(results)
    comparison["baseline_brier"] = round(base_brier, 4)
    comparison["baseline_pr_auc"] = round(y_test_arr.mean(), 3)
    comparison.to_csv(TABLE_DIR / "model_comparison.csv", index=False)
    print("--- Model comparison (test set) ---\n", comparison.to_string(index=False), "\n")

    # Use the better model on cross-validation (not on the test set) as the final one.
    best = comparison.sort_values("cv_auc_mean", ascending=False).iloc[0]["model"]
    p_best = scores[best]
    print(f"Selected on cross-validation: {best}\n")

    # ---- Where the model helps: deciles ----------------------------------
    deciles = decile_table(y_test_arr, p_best)
    deciles.to_csv(TABLE_DIR / "model_deciles.csv", index=False)
    print("--- Risk deciles (decile 1 = highest predicted risk) ---\n",
          deciles.to_string(index=False), "\n")

    # ---- What drives risk: permutation importance ------------------------
    imp = permutation_importance(fitted[best], X_test, y_test, scoring="roc_auc",
                                 n_repeats=5, random_state=SEED, n_jobs=1)
    importance = pd.DataFrame({
        "feature": [LABELS[c] for c in X_test.columns],
        "auc_drop": imp.importances_mean.round(4),
        "auc_drop_std": imp.importances_std.round(4),
    }).sort_values("auc_drop", ascending=False)
    importance.to_csv(TABLE_DIR / "model_feature_importance.csv", index=False)
    print("--- Permutation importance (drop in test AUC when feature is shuffled) ---\n",
          importance.to_string(index=False), "\n")

    # ---- Targeting economics ---------------------------------------------
    curves = pd.concat([savings_curve(y_test_arr, p_best, e) for e in (0.10, 0.20, 0.30)])
    curves.to_csv(TABLE_DIR / "targeting_savings_curve.csv", index=False)
    main_curve = curves[curves["effectiveness"] == EFFECTIVENESS]
    top = main_curve.loc[main_curve["net_savings_usd_per_10k"].idxmax()]
    print(f"--- Targeting, assuming ${COST_PER_INTERVENTION_USD} per patient and "
          f"{int(EFFECTIVENESS * 100)}% effectiveness ---")
    print(main_curve.to_string(index=False), "\n")
    print(f"Best targeting level: top {int(top.share_treated_pct)}% of patients, "
          f"net savings ${top.net_savings_usd_per_10k:,.0f} per 10,000 patients.\n")

    # ---- Charts -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5.2))
    for name, colour in (("logistic", GREY), ("gradient_boosting", BLUE)):
        fpr, tpr, _ = roc_curve(y_test_arr, scores[name])
        auc = comparison.set_index("model").loc[name, "test_auc"]
        ax.plot(fpr, tpr, color=colour, linewidth=2,
                label=f"{name.replace('_', ' ').title()} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#c9ced6", linestyle="--", label="Random guess (AUC 0.500)")
    ax.set_xlabel("False positive rate", color=MUTED)
    ax.set_ylabel("True positive rate", color=MUTED)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    style(ax, "Model ranking of readmission risk",
          "ROC curve on the held-out test set (14,000 patients)")
    save(fig, "07_roc_curve.png")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(deciles["decile"].astype(str), deciles["actual_rate_pct"],
                  color=BLUE, width=0.6)
    ax.axhline(100 * y_test_arr.mean(), color=GREY, linestyle="--", linewidth=1)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5, color=INK)
    ax.set_xlabel("Risk decile (1 = highest predicted risk)", color=MUTED)
    ax.set_ylim(0, deciles["actual_rate_pct"].max() * 1.2)
    ax.grid(axis="x", visible=False)
    style(ax, "Actual readmission rate by predicted-risk decile",
          "Test set. Dashed line: overall rate. A good model slopes steadily down.")
    save(fig, "08_risk_deciles.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for eff, colour in ((0.10, GREY), (0.20, BLUE), (0.30, ORANGE)):
        c = curves[curves["effectiveness"] == eff]
        ax.plot(c["share_treated_pct"], c["net_savings_usd_per_10k"] / 1e3,
                color=colour, linewidth=2, label=f"Program prevents {int(eff * 100)}% (model targeting)")
    rnd = main_curve
    ax.plot(rnd["share_treated_pct"], rnd["random_targeting_net_usd_per_10k"] / 1e3,
            color=BLUE, linewidth=1.5, linestyle=":", label="20% effective, random targeting")
    ax.axhline(0, color="#c9ced6", linewidth=1)
    ax.set_xlabel("Share of patients enrolled in the program, highest risk first (%)", color=MUTED)
    ax.set_ylabel("Net savings, $ thousands per 10,000 patients", color=MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    style(ax, "How many patients should the program target?",
          f"Net of \\${COST_PER_INTERVENTION_USD} program cost per patient; "
          f"\\${COST_PER_READMISSION_USD:,} per readmission.")
    save(fig, "09_targeting_savings.png")

    top_imp = importance.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(top_imp["feature"], top_imp["auc_drop"], color=BLUE, height=0.6,
            xerr=top_imp["auc_drop_std"],
            error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
    ax.set_xlabel("Drop in test AUC when the feature is shuffled", color=MUTED)
    ax.grid(axis="y", visible=False)
    style(ax, "What drives the model's predictions", "Permutation importance, top 8 features")
    save(fig, "10_feature_importance.png")
    print(f"Charts saved to {CHART_DIR}")


if __name__ == "__main__":
    main()
