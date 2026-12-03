-- 30-day readmission rate by the number of inpatient stays in the year
-- before this visit. Past hospital use is a common warning sign.
SELECT
    CASE
        WHEN number_inpatient = 0 THEN '0 prior stays'
        WHEN number_inpatient = 1 THEN '1 prior stay'
        ELSE                           '2 or more prior stays'
    END                                     AS prior_inpatient_stays,
    COUNT(*)                                AS patients,
    SUM(readmit_30)                         AS readmitted_within_30_days,
    ROUND(100.0 * AVG(readmit_30), 2)       AS readmission_rate_pct
FROM encounters_clean
GROUP BY prior_inpatient_stays
ORDER BY prior_inpatient_stays;
