-- 30-day readmission rate by primary diagnosis group,
-- with each group's share of all readmissions.
SELECT
    diagnosis_group,
    COUNT(*)                                            AS patients,
    SUM(readmit_30)                                     AS readmitted_within_30_days,
    ROUND(100.0 * AVG(readmit_30), 2)                   AS readmission_rate_pct,
    ROUND(100.0 * SUM(readmit_30)
          / SUM(SUM(readmit_30)) OVER (), 1)            AS share_of_all_readmissions_pct
FROM encounters_clean
GROUP BY diagnosis_group
ORDER BY readmission_rate_pct DESC;
