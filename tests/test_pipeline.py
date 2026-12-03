"""Automated checks for the pipeline.

Run from the project folder:  python -m pytest tests -q

Part 1 checks the cleaned data (data-quality rules written as SQL).
Part 2 checks the statistics code against answers worked out by hand.
Part 3 checks that the model code has no leakage and that cost maths is right.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import analysis  # noqa: E402
import model  # noqa: E402

DB_PATH = ROOT / "data" / "readmissions.db"


@pytest.fixture(scope="module")
def conn():
    if not DB_PATH.exists():
        pytest.skip("Run src/load_data.py and src/run_sql.py first")
    with sqlite3.connect(DB_PATH) as c:
        yield c


def scalar(conn, sql: str):
    return conn.execute(sql).fetchone()[0]


# ---- Part 1: data quality ------------------------------------------------
def test_one_row_per_patient(conn):
    assert scalar(conn, "SELECT COUNT(*) - COUNT(DISTINCT patient_nbr) FROM encounters_clean") == 0


def test_no_dead_or_hospice_patients_left(conn):
    bad = scalar(conn, """
        SELECT COUNT(*) FROM encounters_clean c
        JOIN encounters_raw r USING (encounter_id)
        WHERE r.discharge_disposition_id IN (11, 13, 14, 19, 20, 21)""")
    assert bad == 0


def test_every_kept_patient_is_that_patients_first_visit(conn):
    wrong = scalar(conn, """
        WITH first_ids AS (
            SELECT patient_nbr, MIN(encounter_id) AS first_id
            FROM encounters_raw GROUP BY patient_nbr)
        SELECT COUNT(*) FROM encounters_clean c
        JOIN first_ids f USING (patient_nbr)
        WHERE c.encounter_id <> f.first_id""")
    assert wrong == 0


def test_flag_matches_original_label(conn):
    assert scalar(conn, """
        SELECT COUNT(*) FROM encounters_clean
        WHERE readmit_30 <> (readmitted = '<30')""") == 0


def test_grouping_columns_have_no_nulls(conn):
    for col in ("age_group", "los_bucket", "diagnosis_group", "department", "readmit_30"):
        assert scalar(conn, f"SELECT COUNT(*) FROM encounters_clean WHERE {col} IS NULL") == 0


def test_length_of_stay_in_valid_range(conn):
    lo, hi = conn.execute(
        "SELECT MIN(time_in_hospital), MAX(time_in_hospital) FROM encounters_clean").fetchone()
    assert (lo, hi) == (1, 14)


def test_segment_counts_add_up_to_total(conn):
    total = scalar(conn, "SELECT COUNT(*) FROM encounters_clean")
    for col in ("age_group", "los_bucket", "diagnosis_group"):
        s = scalar(conn, f"SELECT SUM(n) FROM (SELECT COUNT(*) AS n FROM encounters_clean GROUP BY {col})")
        assert s == total, col


def test_diagnosis_grouping_known_codes(conn):
    cases = {"250.83": "Diabetes", "428": "Circulatory", "486": "Respiratory",
             "V57": "Other", "E909": "Other", "786": "Respiratory"}
    for code, expected in cases.items():
        row = conn.execute(
            "SELECT diagnosis_group FROM encounters_clean WHERE diag_1 = ? LIMIT 1", (code,)).fetchone()
        if row is not None:
            assert row[0] == expected, code


# ---- Part 2: statistics code vs hand calculations ------------------------
def test_wilson_interval_matches_known_value():
    # 10 successes out of 100 -> 95% Wilson interval is about (0.0552, 0.1744).
    lo, hi = analysis.proportion_ci(10, 100)
    assert lo == pytest.approx(0.0552, abs=5e-4)
    assert hi == pytest.approx(0.1744, abs=5e-4)


def test_chi_square_on_constructed_table():
    # 2x2 table with a clear effect: 20% vs 10% readmission, 1000 patients each.
    df = pd.DataFrame({
        "a1c_tested": [1] * 1000 + [0] * 1000,
        "med_changed": [1] * 1000 + [0] * 1000,
        "on_diabetes_med": [1] * 1000 + [0] * 1000,
        "readmit_30": [1] * 200 + [0] * 800 + [1] * 100 + [0] * 900,
    })
    out = analysis.chi_square_tests(df).iloc[0]
    assert out["rate_with_pct"] == 20.0 and out["rate_without_pct"] == 10.0
    assert out["relative_risk"] == 2.0
    # chi2 = N(ad-bc)^2 / ((a+b)(c+d)(a+c)(b+d)) = 2000*(200*900-800*100)^2/(1000*1000*300*1700)
    expected_chi2 = 2000 * (200 * 900 - 800 * 100) ** 2 / (1000 * 1000 * 300 * 1700)
    assert out["chi_square"] == pytest.approx(expected_chi2, abs=0.01)
    assert bool(out["significant"])


def test_chi_square_no_effect_is_not_significant():
    df = pd.DataFrame({
        "a1c_tested": [1] * 1000 + [0] * 1000,
        "med_changed": [1] * 1000 + [0] * 1000,
        "on_diabetes_med": [1] * 1000 + [0] * 1000,
        "readmit_30": [1] * 100 + [0] * 900 + [1] * 100 + [0] * 900,
    })
    assert not analysis.chi_square_tests(df)["significant"].any()


def test_cost_scenario_arithmetic():
    df = pd.DataFrame({
        "readmit_30": [1] * 100 + [0] * 900,
        "time_in_hospital": [7] * 1000,
        "age_group": ["3. 60-79"] * 1000,
    })
    row = analysis.cost_scenarios(df).query("reduction_pct == 20").iloc[0]
    assert row["readmissions_avoided"] == 20
    assert row["savings_usd"] == 20 * analysis.COST_PER_READMISSION_USD


# ---- Part 3: model code ---------------------------------------------------
def test_outcome_is_not_a_model_feature():
    forbidden = {"readmit_30", "readmitted", "race", "gender", "patient_nbr", "encounter_id"}
    assert forbidden.isdisjoint(model.NUMERIC + model.CATEGORICAL)


def test_decile_table_perfect_ranking():
    y = np.array([1] * 100 + [0] * 900)
    p = np.concatenate([np.full(100, 0.9), np.full(900, 0.1)])
    t = model.decile_table(y, p)
    assert t.loc[0, "actual_rate_pct"] == 100.0
    assert t.loc[0, "cumulative_capture_pct"] == 100.0
    assert t["readmitted"].sum() == 100


def test_savings_curve_arithmetic_and_random_baseline():
    y = np.array([1] * 100 + [0] * 900)
    p = np.concatenate([np.full(100, 0.9), np.full(900, 0.1)])  # perfect model
    c = model.savings_curve(y, p, effectiveness=0.2)
    ten = c[c["share_treated_pct"] == 10].iloc[0]  # treat exactly the 100 true cases
    assert ten["readmissions_avoided_per_10k"] == pytest.approx(0.2 * 100 * 10, abs=0.1)
    expected_net = (0.2 * 100 * model.COST_PER_READMISSION_USD
                    - 100 * model.COST_PER_INTERVENTION_USD) * 10
    assert ten["net_savings_usd_per_10k"] == pytest.approx(expected_net, abs=10)
    # Treating everyone: perfect and random targeting must give the same answer.
    full = c[c["share_treated_pct"] == 100].iloc[0]
    assert full["net_savings_usd_per_10k"] == full["random_targeting_net_usd_per_10k"]
