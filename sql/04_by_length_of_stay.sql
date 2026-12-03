-- 30-day readmission rate by length of stay.
SELECT
    los_bucket,
    COUNT(*)                                AS patients,
    SUM(readmit_30)                         AS readmitted_within_30_days,
    ROUND(100.0 * AVG(readmit_30), 2)       AS readmission_rate_pct,
    ROUND(AVG(num_medications), 1)          AS avg_medications
FROM encounters_clean
GROUP BY los_bucket
ORDER BY los_bucket;
