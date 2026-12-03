"""Step 4: build report.html, a single self-contained page (charts embedded)
that shows the results from outputs/tables and outputs/charts."""
import base64
import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
CHARTS = ROOT / "outputs" / "charts"


def img(name: str) -> str:
    data = base64.b64encode((CHARTS / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{name}">'


def fmt(col: str, v) -> str:
    """Format one numeric cell: thousands separators, $ for money, % for shares."""
    if col == "effectiveness":
        return f"{v:.0%}"
    if col.startswith("p_value"):
        return f"{v:.3g}"
    if "usd" in col:
        return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def table(name: str, cols: dict[str, str], where=None) -> str:
    df = pd.read_csv(TABLES / f"{name}.csv")
    if where is not None:
        df = where(df)
    df = df[list(cols)]
    numeric = {c for c in cols if pd.api.types.is_numeric_dtype(df[c])}
    head = "".join(
        f'<th class="{"num" if c in numeric else ""}">{html.escape(label)}</th>'
        for c, label in cols.items()
    )
    body = ""
    for r in df.itertuples(index=False):
        cells = ""
        for c, v in zip(cols, r):
            if c in numeric:
                cells += f'<td class="num">{fmt(c, v)}</td>'
            else:
                cells += f"<td>{html.escape(str(v))}</td>"
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


overall = pd.read_csv(TABLES / "01_overall_readmission.csv").iloc[0]
chi = pd.read_csv(TABLES / "stat_chi_square_tests.csv")

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Healthcare Readmission Analysis</title>
<style>
:root {{ --bg:#fff; --ink:#1f2933; --muted:#6b7280; --line:#e6e9ee; --card:#f6f8fb; --blue:#2a78d6; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg:#14181d; --ink:#e8ecf1; --muted:#9aa4b2; --line:#2a313a; --card:#1c2128; --blue:#6aa6f0; }}
}}
body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.55 system-ui,sans-serif; }}
main {{ max-width:980px; margin:0 auto; padding:32px 16px 64px; }}
h1 {{ margin:0 0 4px; font-size:28px; }}
h2 {{ margin:40px 0 12px; font-size:20px; border-bottom:1px solid var(--line); padding-bottom:6px; }}
.sub {{ color:var(--muted); margin:0 0 24px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; }}
.kpi {{ background:var(--card); border-radius:10px; padding:14px 16px; }}
.kpi b {{ display:block; font-size:26px; color:var(--blue); }}
.kpi span {{ color:var(--muted); font-size:14px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr)); gap:16px; align-items:start; margin-bottom:16px; }}
img {{ display:block; width:100%; height:auto; border:1px solid var(--line); border-radius:8px; background:#fff; }}
h2 + img, .scroll + img {{ max-width:720px; margin:0 auto 16px; }}
.scroll {{ overflow-x:auto; margin:12px 0 16px; border:1px solid var(--line); border-radius:8px; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; font-variant-numeric:tabular-nums; }}
th,td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }}
th, td:not(.num) {{ white-space:normal; }}
th {{ vertical-align:bottom; }}
@media (max-width:700px) {{
  table {{ font-size:12.5px; }}
  th, td {{ padding:6px 6px; }}
}}
th.num, td.num {{ text-align:right; }}
th {{ color:var(--muted); font-weight:600; background:var(--card); }}
tbody tr:last-child td {{ border-bottom:0; }}
tbody tr:hover td {{ background:var(--card); }}
.cap {{ color:var(--muted); font-size:13px; margin:-8px 0 16px; }}
.note {{ background:var(--card); border-left:4px solid var(--blue); padding:12px 16px; border-radius:6px; }}
</style></head><body><main>
<h1>Healthcare Readmission &amp; Cost Optimization</h1>
<p class="sub">Diabetes 130-US Hospitals (1999-2008) &middot; SQL + Python (SciPy, statsmodels)</p>

<div class="kpis">
<div class="kpi"><b>{int(overall.patients):,}</b><span>patients analysed</span></div>
<div class="kpi"><b>{overall.readmission_rate_pct}%</b><span>readmitted within 30 days</span></div>
<div class="kpi"><b>{int(overall.readmitted_within_30_days):,}</b><span>readmissions</span></div>
<div class="kpi"><b>{overall.avg_length_of_stay_days}</b><span>average stay (days)</span></div>
</div>

<h2>1. Who comes back? (SQL segmentation)</h2>
<div class="grid">{img("01_rate_by_age_group.png")}{img("03_rate_by_length_of_stay.png")}
{img("02_rate_by_diagnosis.png")}{img("04_rate_by_department.png")}</div>

<h2>2. Prior hospital use is the strongest warning sign</h2>
<div class="scroll">{table("06_by_prior_inpatient_visits", {"prior_inpatient_stays":"Prior inpatient stays (past year)","patients":"Patients","readmission_rate_pct":"30-day readmission %"})}</div>

<h2>3. Riskiest patient segments</h2>
<div class="scroll">{table("07_high_risk_segments", {"age_group":"Age","diagnosis_group":"Diagnosis","los_bucket":"Stay","patients":"Patients","readmission_rate_pct":"Readmit %","lift_vs_overall":"Lift vs average"})}</div>

<h2>4. Do follow-up treatments reduce readmissions? (hypothesis tests)</h2>
{img("05_treatment_comparison.png")}
<div class="scroll">{table("stat_chi_square_tests", {"treatment":"Treatment","rate_with_pct":"Rate with %","rate_without_pct":"Rate without %","relative_risk":"Relative risk","chi_square":"Chi-square","p_value_bonferroni":"p (Bonferroni)"})}</div>
<p class="note"><b>Honest reading:</b> the HbA1c test is linked to fewer readmissions, but the link is
borderline once age, diagnosis, stay length and prior visits are controlled for (odds ratio 0.93, p = 0.055).
Patients on diabetes medication are readmitted more, most likely because they are sicker to begin with.
This is observational data: it shows association, not proof of cause.</p>

<h2>5. Can we predict who will be readmitted? (machine learning)</h2>
<p>Two models were trained on 80% of patients and judged once on the untouched 20%.
Race and gender are not used as inputs.</p>
<div class="scroll">{table("model_comparison", {"model":"Model","cv_auc_mean":"5-fold CV AUC","test_auc":"Test AUC","test_auc_ci_low":"95% CI low","test_auc_ci_high":"95% CI high","test_pr_auc":"PR-AUC (random = 0.09)","test_brier":"Brier"})}</div>
<div class="grid">{img("07_roc_curve.png")}{img("08_risk_deciles.png")}</div>
{img("10_feature_importance.png")}
<p class="note"><b>Honest reading:</b> AUC is about 0.62, so the model ranks patients only modestly better than chance.
That is typical for readmission from discharge data alone. The non-linear model is not meaningfully better than
logistic regression (confidence intervals overlap), so the simple model is the better choice. The model is useful at
the extremes: the top 10% of patients by predicted risk are readmitted 17.2% of the time, 1.9 times the average,
and the bottom 10% only 4.1%. Prior inpatient stays and length of stay drive the predictions.
It is a screening tool, not a diagnosis.</p>

<h2>6. How many patients should a follow-up program target?</h2>
{img("09_targeting_savings.png")}
<div class="scroll">{table("targeting_savings_curve", {"effectiveness":"Prevents","share_treated_pct":"Treated %","readmissions_avoided_per_10k":"Avoided / 10k","program_cost_usd_per_10k":"Cost / 10k","net_savings_usd_per_10k":"Net / 10k","random_targeting_net_usd_per_10k":"Random net / 10k"}, where=lambda d: d[d["share_treated_pct"].isin([5, 10, 15, 20, 30, 40, 60, 80, 100])])}</div>
<p class="cap">Selected enrolment levels. The full 5%-step table is in outputs/tables/targeting_savings_curve.csv.</p>
<p class="note"><b>Honest reading:</b> with a $500 program cost per patient and 20% effectiveness, the program only breaks
even for roughly the top 10% of patients (best at 5%, +$74k per 10,000 patients), and random targeting loses money at every size.
If the program prevents 30% of readmissions, it is profitable up to about the top 60% and best at 30% (+$335k per 10,000).
At 10% effectiveness it never pays. The result depends on two assumed numbers, so the table shows all three cases.</p>

<h2>7. Overall cost scenarios (no targeting)</h2>
{img("06_cost_savings_scenarios.png")}
<div class="scroll">{table("cost_scenarios", {"group":"Group","readmissions":"Readmissions","current_cost_usd":"Cost now (USD)","reduction_pct":"Reduction %","readmissions_avoided":"Avoided","savings_usd":"Savings (USD)"})}</div>
<p class="note">Assumes $15,200 per readmission (AHRQ HCUP Statistical Brief #278). Scenarios, not forecasts.</p>
</main></body></html>
"""

(ROOT / "report.html").write_text(page, encoding="utf-8")
print("Wrote", ROOT / "report.html")
