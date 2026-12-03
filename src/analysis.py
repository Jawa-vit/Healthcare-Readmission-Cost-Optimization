"""Step 3: hypothesis tests, adjusted model, cost scenarios and charts.

Reads the cleaned table built by the SQL step and answers three questions:
  1. Are diabetes-care actions during the stay (HbA1c test, medication change,
     diabetes medication) associated with a different 30-day readmission rate?
  2. Does that association remain after adjusting for age, length of stay,
     diagnosis and prior hospital use?
  3. What could a reduction in readmissions be worth in money?

Important: this is observational data. The tests show association, not proof
that a treatment causes fewer readmissions.
"""
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "readmissions.db"
TABLE_DIR = ROOT / "outputs" / "tables"
CHART_DIR = ROOT / "outputs" / "charts"

# ASSUMPTION. The dataset has no cost column. This is the average cost of one
# hospital readmission in the United States (all payers, 2018) as reported by
# AHRQ, Healthcare Cost and Utilization Project, Statistical Brief #278.
# Change this one number to rerun every cost figure.
COST_PER_READMISSION_USD = 15_200

ALPHA = 0.05
BLUE = "#2a78d6"
GREY = "#8a9099"
INK = "#1f2933"
MUTED = "#6b7280"

TREATMENTS = {
    "a1c_tested": "HbA1c test done during stay",
    "med_changed": "Diabetes medication changed",
    "on_diabetes_med": "On diabetes medication",
}


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def proportion_ci(successes: int, n: int) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion."""
    z = 1.96
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def chi_square_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Chi-square test of independence: treatment (yes/no) vs readmitted (yes/no)."""
    rows = []
    n_tests = len(TREATMENTS)
    for col, label in TREATMENTS.items():
        table = pd.crosstab(df[col], df["readmit_30"])
        chi2, p, _, _ = stats.chi2_contingency(table, correction=False)

        n_no, n_yes = table.loc[0].sum(), table.loc[1].sum()
        r_no, r_yes = table.loc[0, 1], table.loc[1, 1]
        rate_no, rate_yes = r_no / n_no, r_yes / n_yes

        # Relative risk with a 95% confidence interval (log method).
        rr = rate_yes / rate_no
        se = np.sqrt(1 / r_yes - 1 / n_yes + 1 / r_no - 1 / n_no)
        rr_lo, rr_hi = np.exp(np.log(rr) - 1.96 * se), np.exp(np.log(rr) + 1.96 * se)

        rows.append(
            {
                "treatment": label,
                "patients_with": n_yes,
                "patients_without": n_no,
                "rate_with_pct": round(100 * rate_yes, 2),
                "rate_without_pct": round(100 * rate_no, 2),
                "difference_points": round(100 * (rate_yes - rate_no), 2),
                "relative_risk": round(rr, 3),
                "rr_ci_low": round(rr_lo, 3),
                "rr_ci_high": round(rr_hi, 3),
                "chi_square": round(chi2, 2),
                "p_value": p,
                # Bonferroni: three tests are run, so each p-value is
                # multiplied by three before comparing it with 0.05.
                "p_value_bonferroni": min(1.0, p * n_tests),
                "cramers_v": round(np.sqrt(chi2 / len(df)), 4),
                "significant": bool(p * n_tests < ALPHA),
            }
        )
    return pd.DataFrame(rows)


def t_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Welch t-test: do readmitted patients differ on numeric measures?"""
    measures = {
        "time_in_hospital": "Length of stay (days)",
        "num_medications": "Number of medications",
        "number_diagnoses": "Number of diagnoses",
    }
    back = df[df["readmit_30"] == 1]
    not_back = df[df["readmit_30"] == 0]
    rows = []
    for col, label in measures.items():
        t, p = stats.ttest_ind(back[col], not_back[col], equal_var=False)
        # Mann-Whitney U does not assume a normal distribution; it is a check
        # that the t-test result does not depend on the skewed data.
        _, p_mw = stats.mannwhitneyu(back[col], not_back[col], alternative="two-sided")
        pooled_sd = np.sqrt((back[col].var() + not_back[col].var()) / 2)
        rows.append(
            {
                "measure": label,
                "mean_readmitted": round(back[col].mean(), 2),
                "mean_not_readmitted": round(not_back[col].mean(), 2),
                "difference": round(back[col].mean() - not_back[col].mean(), 2),
                "t_statistic": round(t, 2),
                "p_value_t_test": p,
                "p_value_mann_whitney": p_mw,
                "cohens_d": round((back[col].mean() - not_back[col].mean()) / pooled_sd, 3),
            }
        )
    return pd.DataFrame(rows)


def adjusted_model(df: pd.DataFrame) -> pd.DataFrame:
    """Logistic regression: treatment effects after adjusting for patient mix."""
    model = smf.logit(
        "readmit_30 ~ a1c_tested + med_changed + on_diabetes_med"
        " + C(age_group) + C(diagnosis_group) + time_in_hospital"
        " + number_inpatient + number_emergency + num_medications",
        data=df,
    ).fit(disp=False)
    ci = model.conf_int()
    out = pd.DataFrame(
        {
            "term": model.params.index,
            "odds_ratio": np.exp(model.params).round(3),
            "ci_low": np.exp(ci[0]).round(3),
            "ci_high": np.exp(ci[1]).round(3),
            "p_value": model.pvalues,
        }
    )
    return out[out["term"] != "Intercept"].reset_index(drop=True)


def cost_scenarios(df: pd.DataFrame) -> pd.DataFrame:
    """Money value of cutting readmissions. These are scenarios, not forecasts."""
    high_risk = df[(df["time_in_hospital"] >= 6) & (df["age_group"] >= "3.")]
    groups = {
        "All patients": df,
        "High-risk group (age 60+, stay of 6+ days)": high_risk,
    }
    rows = []
    for name, g in groups.items():
        readmits = int(g["readmit_30"].sum())
        for cut in (0.10, 0.20, 0.30):
            avoided = readmits * cut
            rows.append(
                {
                    "group": name,
                    "patients": len(g),
                    "readmissions": readmits,
                    "current_cost_usd": readmits * COST_PER_READMISSION_USD,
                    "reduction_pct": int(cut * 100),
                    "readmissions_avoided": round(avoided),
                    "savings_usd": round(avoided * COST_PER_READMISSION_USD),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def style_axes(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=26)
    ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 9),
                textcoords="offset points", fontsize=9.5, color=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c9ced6")
    ax.tick_params(colors=MUTED, length=0, labelsize=9.5)
    ax.set_axisbelow(True)


def rate_bar_chart(table: pd.DataFrame, label_col: str, title: str, filename: str,
                   overall: float, horizontal: bool = False) -> None:
    """Bar chart of readmission rate with the overall rate as a reference line."""
    labels = table[label_col].str.replace(r"^\d+\.\s*", "", regex=True)
    rates = table["readmission_rate_pct"]
    subtitle = "30-day readmission rate, % of patients. Dashed line: overall rate."

    if horizontal:
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(table) + 1.6))
        bars = ax.barh(labels[::-1], rates[::-1], color=BLUE, height=0.62)
        ax.axvline(overall, color=GREY, linestyle="--", linewidth=1)
        ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9, color=INK)
        ax.xaxis.grid(True, color="#e6e9ee", linewidth=0.8)
        ax.set_xlim(0, rates.max() * 1.15)
        ax.margins(y=0.02)
    else:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        bars = ax.bar(labels, rates, color=BLUE, width=0.55)
        ax.axhline(overall, color=GREY, linestyle="--", linewidth=1)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9.5, color=INK)
        ax.yaxis.grid(True, color="#e6e9ee", linewidth=0.8)
        ax.set_ylim(0, rates.max() * 1.18)

    style_axes(ax, title, subtitle)
    fig.tight_layout()
    fig.savefig(CHART_DIR / filename, dpi=150)
    plt.close(fig)


def treatment_chart(df: pd.DataFrame, tests: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(TREATMENTS))
    width = 0.34
    for offset, value, colour, name in ((-width / 2, 1, BLUE, "Yes"), (width / 2, 0, GREY, "No")):
        rates, errs = [], [[], []]
        for col in TREATMENTS:
            g = df[df[col] == value]["readmit_30"]
            rate = g.mean()
            lo, hi = proportion_ci(int(g.sum()), len(g))
            rates.append(100 * rate)
            errs[0].append(100 * (rate - lo))
            errs[1].append(100 * (hi - rate))
        bars = ax.bar(x + offset, rates, width - 0.03, color=colour, label=name,
                      yerr=errs, error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        ax.bar_label(bars, fmt="%.1f%%", padding=8, fontsize=9, color=INK)

    labels = [
        f"{label}\n(p = {p:.3g})"
        for label, p in zip(tests["treatment"], tests["p_value_bonferroni"])
    ]
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 12.5)
    ax.yaxis.grid(True, color="#e6e9ee", linewidth=0.8)
    ax.legend(title="Treatment given", frameon=False, loc="upper right",
              ncols=2, fontsize=9, title_fontsize=9)
    style_axes(ax, "Readmission rate with and without each treatment",
               "30-day readmission rate, %. Black lines: 95% confidence interval. "
               "p-values are Bonferroni-adjusted.")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "05_treatment_comparison.png", dpi=150)
    plt.close(fig)


def cost_chart(costs: pd.DataFrame) -> None:
    g = costs[costs["group"].str.startswith("High-risk")]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    labels = [f"{p}% fewer\nreadmissions" for p in g["reduction_pct"]]
    bars = ax.bar(labels, g["savings_usd"] / 1e6, color=BLUE, width=0.5)
    ax.bar_label(
        bars,
        labels=[f"${s / 1e6:.2f}M\n({a} avoided)" for s, a in
                zip(g["savings_usd"], g["readmissions_avoided"])],
        padding=4, fontsize=9.5, color=INK,
    )
    ax.set_ylim(0, g["savings_usd"].max() / 1e6 * 1.3)
    ax.yaxis.grid(True, color="#e6e9ee", linewidth=0.8)
    style_axes(
        ax,
        "Estimated savings from a program for high-risk patients",
        f"USD millions. Patients aged 60+ with a stay of 6+ days. "
        f"Assumes ${COST_PER_READMISSION_USD:,} per readmission.",
    )
    fig.tight_layout()
    fig.savefig(CHART_DIR / "06_cost_savings_scenarios.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM encounters_clean", conn)
    overall = 100 * df["readmit_30"].mean()
    print(f"{len(df):,} patients, overall 30-day readmission rate {overall:.2f}%\n")

    tests = chi_square_tests(df)
    ttests = t_tests(df)
    model = adjusted_model(df)
    costs = cost_scenarios(df)

    tests.to_csv(TABLE_DIR / "stat_chi_square_tests.csv", index=False)
    ttests.to_csv(TABLE_DIR / "stat_t_tests.csv", index=False)
    model.to_csv(TABLE_DIR / "stat_logistic_regression.csv", index=False)
    costs.to_csv(TABLE_DIR / "cost_scenarios.csv", index=False)

    pd.set_option("display.width", 250)
    print("--- Chi-square tests ---\n", tests.to_string(index=False), "\n")
    print("--- Welch t-tests ---\n", ttests.to_string(index=False), "\n")
    print("--- Logistic regression (odds ratios) ---\n", model.to_string(index=False), "\n")
    print("--- Cost scenarios ---\n", costs.to_string(index=False), "\n")

    def table(name: str) -> pd.DataFrame:
        return pd.read_csv(TABLE_DIR / f"{name}.csv")

    rate_bar_chart(table("02_by_age_group"), "age_group",
                   "Older patients come back more often", "01_rate_by_age_group.png", overall)
    rate_bar_chart(table("03_by_diagnosis_group"), "diagnosis_group",
                   "Readmission rate by primary diagnosis", "02_rate_by_diagnosis.png",
                   overall, horizontal=True)
    rate_bar_chart(table("04_by_length_of_stay"), "los_bucket",
                   "Longer stays are followed by more readmissions",
                   "03_rate_by_length_of_stay.png", overall)
    rate_bar_chart(table("05_by_department"), "department",
                   "Readmission rate by department", "04_rate_by_department.png",
                   overall, horizontal=True)
    treatment_chart(df, tests)
    cost_chart(costs)
    print(f"Charts saved to {CHART_DIR}")


if __name__ == "__main__":
    main()
