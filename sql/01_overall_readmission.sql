-- Headline numbers: how many patients, and how many came back within 30 days.
SELECT
    COUNT(*)                                AS patients,
    SUM(readmit_30)                         AS readmitted_within_30_days,
    ROUND(100.0 * AVG(readmit_30), 2)       AS readmission_rate_pct,
    ROUND(AVG(time_in_hospital), 2)         AS avg_length_of_stay_days,
    ROUND(AVG(num_medications), 1)          AS avg_medications
FROM encounters_clean;
