-- 30-day readmission rate per department (the admitting physician's specialty).
-- Departments with fewer than 300 patients are left out: a rate from a small
-- group moves a lot by chance and would give a misleading ranking.
-- The last column compares each department with the overall hospital rate.
WITH overall AS (
    SELECT AVG(readmit_30) AS overall_rate
    FROM encounters_clean
),
department_stats AS (
    SELECT
        department,
        COUNT(*)            AS patients,
        SUM(readmit_30)     AS readmitted_within_30_days,
        AVG(readmit_30)     AS rate
    FROM encounters_clean
    WHERE department <> 'Not recorded'
    GROUP BY department
    HAVING COUNT(*) >= 300
)
SELECT
    RANK() OVER (ORDER BY d.rate DESC)                  AS rank_by_rate,
    d.department,
    d.patients,
    d.readmitted_within_30_days,
    ROUND(100.0 * d.rate, 2)                            AS readmission_rate_pct,
    ROUND(100.0 * (d.rate - o.overall_rate), 2)         AS points_vs_overall
FROM department_stats AS d
CROSS JOIN overall AS o
ORDER BY rank_by_rate;
