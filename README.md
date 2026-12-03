<h1 align="center">Healthcare Readmission & Cost Optimization</h1>

<p align="center">
  <b>Which patients return to the hospital within 30 days, what predicts it, and what could a follow-up program save?</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="SQL" src="https://img.shields.io/badge/SQL-SQLite-003B57?logo=sqlite&logoColor=white">
  <img alt="SciPy" src="https://img.shields.io/badge/SciPy-statistics-8CAAE6?logo=scipy&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-15%20passing-2ea44f">
</p>

<p align="center">
  <img src="outputs/charts/08_risk_deciles.png" width="640" alt="Actual readmission rate by predicted risk decile">
</p>

---

## Summary

A hospital readmission within 30 days is costly for payers and providers and often avoidable. This project analyses **69,970 diabetic patients** from 130 US hospitals and answers four questions:

| # | Question | Tools |
|---|---|---|
| 1 | Which patient groups are readmitted most? | SQL: CTEs, window functions, CASE bucketing |
| 2 | Do follow-up treatments really reduce readmissions? | Chi-square, Welch t-test, logistic regression |
| 3 | Can we predict who is at risk? | Logistic regression, gradient boosting, cross-validation |
| 4 | How many patients should a follow-up program target to save money? | Cost model with sensitivity analysis |

**Overall, 8.97% of patients (6,277) were readmitted within 30 days.**

## Contents

[Key findings](#key-findings) ·
[Do follow-up treatments work?](#do-follow-up-treatments-reduce-readmissions) ·
[Risk model](#predicting-readmission-risk) ·
[Cost and targeting](#cost-and-targeting) ·
[Charts](#charts) ·
[Project structure](#project-structure) ·
[Data cleaning](#data-cleaning-decisions) ·
[Limitations](#limitations) ·
[Run it](#run-it)

---

## Key findings

| Finding | Evidence |
|---|---|
| **Prior hospital use is the strongest warning sign** | 8.1% readmitted with no prior stay, **21.5%** with two or more. Adjusted odds ratio 1.41 per extra prior stay (p < 0.001) |
| Older patients come back more often | 6.7% (under 40) rising to 10.6% (80 and over) |
| Longer stays are followed by more readmissions | 7.1% (1-2 days) vs 11.5% (6-9 days) |
| Departments differ a lot | Vascular surgery 12.0% vs obstetrics/gynecology 3.7% |
| Riskiest segment | Age 60-79, diabetes primary diagnosis, 6-9 day stay: 16.2%, 1.8x the average |

<table>
<tr>
<td><img src="outputs/charts/01_rate_by_age_group.png" alt="Readmission rate by age group"></td>
<td><img src="outputs/charts/03_rate_by_length_of_stay.png" alt="Readmission rate by length of stay"></td>
</tr>
</table>

## Do follow-up treatments reduce readmissions?

| Treatment | Rate with | Rate without | Chi-square p (Bonferroni) | After adjustment |
|---|---|---|---|---|
| HbA1c test during stay | 8.4% | 9.1% | 0.033 | OR 0.93, p = 0.055, not significant |
| Diabetes medication changed | 9.4% | 8.6% | 0.0003 | OR 0.98, p = 0.49, no effect |
| On diabetes medication | 9.4% | 7.5% | < 0.001 | OR 1.23, p < 0.001 |

> **Honest reading.** The HbA1c test is the only treatment linked to *fewer* readmissions (about 8% lower relative risk), and that link is borderline once age, diagnosis, stay length and prior visits are controlled for. Patients on diabetes medication are readmitted *more*, most likely because they are sicker to begin with, not because the drugs hurt. This is observational data: it shows association, not proof of cause. A randomized trial or matched comparison would be needed for that.

<p align="center"><img src="outputs/charts/05_treatment_comparison.png" width="640" alt="Readmission rate with and without each treatment"></p>

## Predicting readmission risk

Two models were trained on 80% of patients and judged once on the held-out 20%. Race and gender are **not** model inputs.

| Model | 5-fold CV AUC | Test AUC (95% CI) | PR-AUC (random = 0.09) |
|---|---|---|---|
| Logistic regression | 0.611 | 0.618 (0.602-0.635) | 0.145 |
| Gradient boosting | 0.612 | 0.624 (0.607-0.640) | 0.151 |

- **AUC of about 0.62 is modest.** Readmission is hard to predict from discharge data alone. I report the number as it is instead of tuning it up.
- **The two models are statistically tied** (confidence intervals overlap), so the extra complexity of boosting is not justified. Logistic regression is the model I would deploy because it can be explained to clinicians. The code picks the model on cross-validation, which marginally favours boosting.
- **It works at the extremes.** The top 10% of patients by predicted risk are readmitted 17.2% of the time (1.9x average); the bottom 10% only 4.1%. The top 30% contain 45% of all readmissions.
- **Drivers:** prior inpatient stays, then length of stay, age and diagnosis group (permutation importance).

<table>
<tr>
<td><img src="outputs/charts/07_roc_curve.png" alt="ROC curve"></td>
<td><img src="outputs/charts/10_feature_importance.png" alt="Feature importance"></td>
</tr>
</table>

## Cost and targeting

The dataset has no cost column, so the cost inputs are **assumptions**, set at the top of `src/model.py` and `src/analysis.py`:

- **$15,200 per readmission:** average adult readmission cost from [AHRQ HCUP Statistical Brief #278](https://hcup-us.ahrq.gov/reports/statbriefs/sb278-Conditions-Frequent-Readmissions-By-Payer-2018.jsp)
- **$500 per patient enrolled** in a follow-up program (assumed)
- **10%, 20% or 30%** of readmissions prevented among enrolled patients (assumed)

**Without targeting.** Patients aged 60+ with a stay of 6+ days are 20% of patients but 27% of readmissions (1,670 readmissions, $25.4M at the assumed cost). Cutting those by 10% / 20% / 30% saves $2.5M / $5.1M / $7.6M.

**With risk-based targeting.** Net savings per 10,000 patients, enrolling the highest-risk patients first:

| Program prevents | Profitable when enrolling | Best case |
|---|---|---|
| 10% of readmissions | never | loses money at every size |
| 20% | top 10% by risk or fewer | +$74k (top 5%) |
| 30% | up to the top 60% | +$335k (top 30%) |

Random targeting loses money at every size, so the risk model is what makes a small program pay. The answer depends heavily on how effective the program really is, which this data cannot tell us.

<p align="center"><img src="outputs/charts/09_targeting_savings.png" width="640" alt="Net savings by share of patients targeted"></p>

## Charts

All 10 charts are in [`outputs/charts/`](outputs/charts). A single-page dashboard with every chart and table is generated as `report.html` (open it in any browser).

<table>
<tr>
<td><img src="outputs/charts/02_rate_by_diagnosis.png" alt="By diagnosis"></td>
<td><img src="outputs/charts/04_rate_by_department.png" alt="By department"></td>
</tr>
<tr>
<td><img src="outputs/charts/06_cost_savings_scenarios.png" alt="Cost savings scenarios"></td>
<td><img src="outputs/charts/08_risk_deciles.png" alt="Risk deciles"></td>
</tr>
</table>

---

## Project structure

```
healthcare-readmission/
├── run_all.py                 runs every step in order
├── requirements.txt
├── report.html                single-page dashboard (generated)
├── sql/
│   ├── 00_clean_encounters.sql    cleaning + grouping columns
│   └── 01..07_*.sql               age, diagnosis, stay, department, prior stays, risky segments
├── src/
│   ├── load_data.py               downloads data, loads into SQLite
│   ├── run_sql.py                 runs the SQL files, saves CSVs
│   ├── analysis.py                hypothesis tests, regression, cost scenarios, charts
│   ├── model.py                   risk model, validation, targeting economics
│   └── build_report.py            builds report.html
├── tests/test_pipeline.py         15 data-quality and unit tests
└── outputs/
    ├── charts/                    10 PNG charts
    └── tables/                    result tables as CSV
```

**Quality checks**
- **15 automated tests** cover SQL data-quality rules (one row per patient, no dead or hospice patients, each kept visit is the patient's first, no nulls in grouping columns, segment counts add up), the statistics code against hand-calculated answers, and the model code (outcome and race/gender are never features, savings arithmetic).
- **No leakage:** one row per patient, stratified split with a fixed seed, test set used once, only discharge-time information as inputs.

**Techniques**
- *SQL:* CTEs, `ROW_NUMBER` / `RANK` / `SUM() OVER ()`, `CASE` bucketing of age, stay length and ICD-9 codes, `CROSS JOIN` against an overall-rate CTE for lift, `HAVING` to drop small groups.
- *Python:* chi-square with Bonferroni correction, relative risk with confidence intervals, Welch t-test with Mann-Whitney check, Cramer's V and Cohen's d, logistic regression for adjusted odds ratios, Wilson intervals, bootstrap AUC intervals, permutation importance.

## Data cleaning decisions

Every rule is in [`sql/00_clean_encounters.sql`](sql/00_clean_encounters.sql).

1. **One visit per patient (the first).** Repeat visits by the same person are not independent, which breaks the assumptions of the tests.
2. **Removed patients who died or went to hospice.** They cannot be readmitted, so keeping them would understate the rate.
3. **Removed 3 rows with unknown gender.**
4. **Missing medical specialty** is kept as "Not recorded" and left out of the department ranking only.
5. **A1C result "None"** means the test was not done. That is real information, so it is not treated as missing.

## Limitations

- Observational data: association only, no causal claims.
- Treatment flags are coarse (test done or not, medication changed or not) and say nothing about the quality of follow-up care after discharge.
- "Department" is the admitting physician's specialty, not the ward. 48% of patients have no specialty recorded and are left out of the department ranking.
- The 8.97% rate is lower than national readmission figures. This dataset covers diabetic patients from 1999-2008 and, after cleaning, first visits only, so it should not be compared directly with other sources.
- Cost inputs are assumed national averages, not hospital-specific.
- The data may not describe current practice.

## Run it

**Data:** [Diabetes 130-US Hospitals, 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) from the UCI Machine Learning Repository (also on Kaggle). It is downloaded automatically on first run and is not stored in this repository.

```bash
pip install -r requirements.txt
python run_all.py          # load data, SQL, statistics, tests, model, report
```

Or step by step:

```bash
python src/load_data.py    # download data, build the SQLite database
python src/run_sql.py      # clean data and run all SQL files
python src/analysis.py     # statistics, cost scenarios, charts
python -m pytest tests -q  # data-quality and unit tests
python src/model.py        # risk model and targeting analysis
python src/build_report.py # report.html
```

Requires Python 3.10+. Tested with pandas 2.2, SciPy 1.15, statsmodels 0.14, scikit-learn 1.7, matplotlib 3.10.

---

<p align="center">Built by <a href="https://github.com/Jawa-vit">Jawa-vit</a> as a data analytics portfolio project.</p>
