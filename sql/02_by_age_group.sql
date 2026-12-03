-- 30-day readmission rate by age group.
SELECT
    age_group,
    COUNT(*)                                AS patients,
    SUM(readmit_30)                         AS readmitted_within_30_days,
    ROUND(100.0 * AVG(readmit_30), 2)       AS readmission_rate_pct,
    ROUND(AVG(time_in_hospital), 2)         AS avg_length_of_stay_days
FROM encounters_clean
GROUP BY age_group
ORDER BY age_group;
