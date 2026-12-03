-- The riskiest patient segments: every combination of age group, diagnosis
-- group and length of stay with at least 300 patients, ranked by readmission
-- rate. "lift" is the segment rate divided by the overall rate, so a lift of
-- 1.5 means the segment is readmitted 50% more often than the average patient.
WITH overall AS (
    SELECT AVG(readmit_30) AS overall_rate
    FROM encounters_clean
),
segments AS (
    SELECT
        age_group,
        diagnosis_group,
        los_bucket,
        COUNT(*)            AS patients,
        SUM(readmit_30)     AS readmitted_within_30_days,
        AVG(readmit_30)     AS rate
    FROM encounters_clean
    GROUP BY age_group, diagnosis_group, los_bucket
    HAVING COUNT(*) >= 300
)
SELECT
    s.age_group,
    s.diagnosis_group,
    s.los_bucket,
    s.patients,
    s.readmitted_within_30_days,
    ROUND(100.0 * s.rate, 2)                AS readmission_rate_pct,
    ROUND(s.rate / o.overall_rate, 2)       AS lift_vs_overall
FROM segments AS s
CROSS JOIN overall AS o
ORDER BY s.rate DESC
LIMIT 10;
