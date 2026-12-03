-- Build the analysis table `encounters_clean` from the raw data.
--
-- Cleaning rules:
--   1. Keep one visit per patient: the first one (lowest encounter_id).
--      Many patients appear several times. Repeated visits by the same patient
--      are not independent, and the statistical tests assume independent rows.
--   2. Remove patients who died or went to hospice. They cannot be readmitted,
--      so keeping them would make the readmission rate look lower than it is.
--   3. Remove the 3 rows with an unknown gender.
--   4. Add the grouping columns used by every later query:
--      age_group, los_bucket, diagnosis_group, and the 0/1 flag readmit_30.

DROP TABLE IF EXISTS encounters_clean;

CREATE TABLE encounters_clean AS
WITH first_visit AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY patient_nbr
            ORDER BY encounter_id
        ) AS visit_rank
    FROM encounters_raw
)
SELECT
    encounter_id,
    patient_nbr,
    race,
    gender,
    age,

    CASE
        WHEN age IN ('[0-10)', '[10-20)', '[20-30)', '[30-40)') THEN '1. Under 40'
        WHEN age IN ('[40-50)', '[50-60)')                      THEN '2. 40-59'
        WHEN age IN ('[60-70)', '[70-80)')                      THEN '3. 60-79'
        ELSE                                                         '4. 80 and over'
    END AS age_group,

    time_in_hospital,

    CASE
        WHEN time_in_hospital <= 2 THEN '1. 1-2 days'
        WHEN time_in_hospital <= 5 THEN '2. 3-5 days'
        WHEN time_in_hospital <= 9 THEN '3. 6-9 days'
        ELSE                            '4. 10-14 days'
    END AS los_bucket,

    COALESCE(medical_specialty, 'Not recorded') AS department,

    diag_1,

    -- Group the primary ICD-9 diagnosis code into clinical categories.
    -- Codes that start with V or E are supplementary codes, not diseases.
    CASE
        WHEN diag_1 IS NULL                                  THEN 'Other'
        WHEN diag_1 LIKE 'V%' OR diag_1 LIKE 'E%'            THEN 'Other'
        WHEN CAST(diag_1 AS REAL) >= 250
         AND CAST(diag_1 AS REAL) <  251                     THEN 'Diabetes'
        WHEN CAST(diag_1 AS REAL) BETWEEN 390 AND 459
          OR CAST(diag_1 AS REAL) = 785                      THEN 'Circulatory'
        WHEN CAST(diag_1 AS REAL) BETWEEN 460 AND 519
          OR CAST(diag_1 AS REAL) = 786                      THEN 'Respiratory'
        WHEN CAST(diag_1 AS REAL) BETWEEN 520 AND 579
          OR CAST(diag_1 AS REAL) = 787                      THEN 'Digestive'
        WHEN CAST(diag_1 AS REAL) BETWEEN 580 AND 629
          OR CAST(diag_1 AS REAL) = 788                      THEN 'Genitourinary'
        WHEN CAST(diag_1 AS REAL) BETWEEN 710 AND 739        THEN 'Musculoskeletal'
        WHEN CAST(diag_1 AS REAL) BETWEEN 800 AND 999        THEN 'Injury'
        WHEN CAST(diag_1 AS REAL) BETWEEN 140 AND 239        THEN 'Neoplasms'
        ELSE                                                      'Other'
    END AS diagnosis_group,

    num_lab_procedures,
    num_procedures,
    num_medications,
    number_outpatient,
    number_emergency,
    number_inpatient,
    number_diagnoses,

    A1Cresult                                         AS a1c_result,
    CASE WHEN A1Cresult <> 'None' THEN 1 ELSE 0 END   AS a1c_tested,
    CASE WHEN change = 'Ch'       THEN 1 ELSE 0 END   AS med_changed,
    CASE WHEN diabetesMed = 'Yes' THEN 1 ELSE 0 END   AS on_diabetes_med,

    readmitted,
    CASE WHEN readmitted = '<30' THEN 1 ELSE 0 END    AS readmit_30

FROM first_visit
WHERE visit_rank = 1
  AND discharge_disposition_id NOT IN (11, 13, 14, 19, 20, 21)  -- died or hospice
  AND gender IN ('Male', 'Female');

CREATE INDEX idx_clean_department ON encounters_clean (department);
CREATE INDEX idx_clean_diagnosis  ON encounters_clean (diagnosis_group);
