-- =====================================================================
-- 03_analysis_queries.hql
-- Descriptive & diagnostic analytics on the curated Hive warehouse.
-- All revenue figures use only non-returned lines (is_returned = 0).
--
-- Run all :  hive -f 03_analysis_queries.hql
-- Export  :  hive -e "USE retail_bda; SELECT ..." > result.tsv
-- =====================================================================
USE retail_bda;

SET hivevar:ref_date=2026-12-01;     -- "today" for recency in RFM
SET hivevar:cutoff=2026-08-31;       -- end of the churn observation window
SET hivevar:label_end=2026-11-30;    -- end of the churn label window

-- ---------------------------------------------------------------------
-- Q1. Monthly sales trend (partition pruning-friendly: grouped by partition cols)
-- ---------------------------------------------------------------------
SELECT sale_year, sale_month,
       ROUND(SUM(net_amount), 2)                               AS revenue,
       COUNT(DISTINCT invoice_id)                              AS invoices,
       COUNT(DISTINCT customer_id)                             AS active_customers,
       ROUND(SUM(net_amount) / COUNT(DISTINCT invoice_id), 2)  AS avg_order_value
FROM fact_sales
WHERE is_returned = 0
GROUP BY sale_year, sale_month
ORDER BY sale_year, sale_month;

-- Q1b. Month-over-month growth using the LAG window function
SELECT sale_year, sale_month, revenue,
       ROUND(100 * (revenue - LAG(revenue) OVER (ORDER BY sale_year, sale_month))
             / LAG(revenue) OVER (ORDER BY sale_year, sale_month), 2) AS mom_growth_pct
FROM (
    SELECT sale_year, sale_month, SUM(net_amount) AS revenue
    FROM fact_sales WHERE is_returned = 0
    GROUP BY sale_year, sale_month
) m
ORDER BY sale_year, sale_month;

-- ---------------------------------------------------------------------
-- Q2. Category performance: revenue, units, gross profit and margin
-- ---------------------------------------------------------------------
SELECT p.category,
       ROUND(SUM(f.net_amount), 2)                                      AS revenue,
       SUM(f.quantity)                                                  AS units_sold,
       ROUND(SUM(f.net_amount - f.quantity * p.cost_price), 2)          AS gross_profit,
       ROUND(100 * SUM(f.net_amount - f.quantity * p.cost_price)
             / SUM(f.net_amount), 2)                                    AS margin_pct
FROM fact_sales f JOIN dim_product p ON f.product_id = p.product_id
WHERE f.is_returned = 0
GROUP BY p.category
ORDER BY revenue DESC;

-- ---------------------------------------------------------------------
-- Q3. Top 10 products by revenue
-- ---------------------------------------------------------------------
SELECT p.product_name, p.category,
       ROUND(SUM(f.net_amount), 2) AS revenue,
       SUM(f.quantity)             AS units_sold
FROM fact_sales f JOIN dim_product p ON f.product_id = p.product_id
WHERE f.is_returned = 0
GROUP BY p.product_name, p.category
ORDER BY revenue DESC
LIMIT 10;

-- ---------------------------------------------------------------------
-- Q4. Channel x payment-mode mix (share of invoices)
-- ---------------------------------------------------------------------
SELECT channel, payment_mode,
       COUNT(DISTINCT invoice_id) AS invoices,
       ROUND(100 * COUNT(DISTINCT invoice_id) /
             SUM(COUNT(DISTINCT invoice_id)) OVER (), 2) AS pct_of_all_invoices
FROM fact_sales
GROUP BY channel, payment_mode
ORDER BY invoices DESC;

-- ---------------------------------------------------------------------
-- Q5. Regional performance (customer region from the dimension table)
-- ---------------------------------------------------------------------
SELECT c.region, c.city,
       COUNT(DISTINCT f.customer_id)  AS customers,
       ROUND(SUM(f.net_amount), 2)    AS revenue,
       ROUND(SUM(f.net_amount) / COUNT(DISTINCT f.customer_id), 2) AS revenue_per_customer
FROM fact_sales f JOIN dim_customer c ON f.customer_id = c.customer_id
WHERE f.is_returned = 0
GROUP BY c.region, c.city
ORDER BY revenue DESC;

-- ---------------------------------------------------------------------
-- Q6. Return rate by category (share of lines returned)
-- ---------------------------------------------------------------------
SELECT p.category,
       COUNT(*)                                   AS lines,
       SUM(f.is_returned)                         AS returned_lines,
       ROUND(100 * SUM(f.is_returned) / COUNT(*), 2) AS return_rate_pct
FROM fact_sales f JOIN dim_product p ON f.product_id = p.product_id
GROUP BY p.category
ORDER BY return_rate_pct DESC;

-- ---------------------------------------------------------------------
-- Q7. Discount band vs. units and revenue per line
-- ---------------------------------------------------------------------
SELECT discount_pct,
       COUNT(*)                         AS lines,
       ROUND(AVG(quantity), 3)          AS avg_qty_per_line,
       ROUND(AVG(net_amount), 2)        AS avg_revenue_per_line
FROM fact_sales
WHERE is_returned = 0
GROUP BY discount_pct
ORDER BY discount_pct;

-- ---------------------------------------------------------------------
-- Q8. Weekend vs weekday behaviour (DAYOFWEEK: 1 = Sunday ... 7 = Saturday)
-- ---------------------------------------------------------------------
SELECT CASE WHEN DAYOFWEEK(invoice_date) IN (1, 7) THEN 'Weekend' ELSE 'Weekday' END AS day_type,
       COUNT(DISTINCT invoice_id)  AS invoices,
       ROUND(SUM(net_amount), 2)   AS revenue
FROM fact_sales
WHERE is_returned = 0
GROUP BY CASE WHEN DAYOFWEEK(invoice_date) IN (1, 7) THEN 'Weekend' ELSE 'Weekday' END;

-- ---------------------------------------------------------------------
-- Q9. RFM scores with NTILE(5) (5 = best). Saved as a table.
--     Recency is "days since last purchase", so a SMALL recency is GOOD:
--     NTILE over recency DESC gives the most recent customers score 5.
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS rfm_scores;
CREATE TABLE rfm_scores STORED AS ORC AS
SELECT customer_id, recency, frequency, monetary,
       NTILE(5) OVER (ORDER BY recency DESC)  AS r_score,
       NTILE(5) OVER (ORDER BY frequency ASC) AS f_score,
       NTILE(5) OVER (ORDER BY monetary ASC)  AS m_score
FROM (
    SELECT customer_id,
           DATEDIFF('${hivevar:ref_date}', MAX(invoice_date)) AS recency,
           COUNT(DISTINCT invoice_id)                         AS frequency,
           ROUND(SUM(net_amount), 2)                          AS monetary
    FROM fact_sales
    WHERE is_returned = 0
    GROUP BY customer_id
) t;

SELECT r_score, COUNT(*) AS customers, ROUND(AVG(monetary), 2) AS avg_monetary
FROM rfm_scores GROUP BY r_score ORDER BY r_score;

-- ---------------------------------------------------------------------
-- Q10. Cohort retention: customers grouped by first-purchase month, and how
--      many are still buying k months later.
-- ---------------------------------------------------------------------
WITH first_buy AS (
    SELECT customer_id, TRUNC(MIN(invoice_date), 'MM') AS cohort_month
    FROM fact_sales GROUP BY customer_id
),
activity AS (
    SELECT DISTINCT customer_id, TRUNC(invoice_date, 'MM') AS active_month
    FROM fact_sales
)
SELECT fb.cohort_month,
       CAST(MONTHS_BETWEEN(a.active_month, fb.cohort_month) AS INT) AS months_since_first,
       COUNT(DISTINCT a.customer_id)                                AS active_customers
FROM first_buy fb JOIN activity a ON fb.customer_id = a.customer_id
GROUP BY fb.cohort_month, CAST(MONTHS_BETWEEN(a.active_month, fb.cohort_month) AS INT)
ORDER BY fb.cohort_month, months_since_first;

-- ---------------------------------------------------------------------
-- Q11. Market-basket: top product pairs bought in the same invoice.
--      Inequality is in WHERE (not ON) so Hive can run it as a plain equi-join.
-- ---------------------------------------------------------------------
WITH basket AS (
    SELECT DISTINCT invoice_id, product_id
    FROM fact_sales WHERE is_returned = 0
)
SELECT pa.product_name AS item_a, pb.product_name AS item_b, COUNT(*) AS pair_count
FROM basket a
JOIN basket b      ON a.invoice_id = b.invoice_id
JOIN dim_product pa ON a.product_id = pa.product_id
JOIN dim_product pb ON b.product_id = pb.product_id
WHERE a.product_id < b.product_id
GROUP BY pa.product_name, pb.product_name
ORDER BY pair_count DESC
LIMIT 20;

-- ---------------------------------------------------------------------
-- Q12. Churn modelling dataset built entirely in Hive (scales to billions
--      of rows). Customers active in the 180 days before the cutoff are the
--      "active base"; label churned = 1 if they place NO invoice in the
--      following 91 days. Features use only data on/before the cutoff, so
--      there is no leakage of future information.
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS churn_dataset;
CREATE TABLE churn_dataset STORED AS ORC AS
WITH hist AS (
    SELECT customer_id,
           DATEDIFF('${hivevar:cutoff}', MAX(invoice_date))                 AS recency_days,
           COUNT(DISTINCT invoice_id)                                       AS frequency,
           ROUND(SUM(CASE WHEN is_returned = 0 THEN net_amount ELSE 0 END), 2) AS monetary,
           ROUND(AVG(discount_pct), 2)                                      AS avg_discount,
           ROUND(SUM(is_returned) / COUNT(*), 4)                            AS return_rate,
           ROUND(AVG(rating), 3)                                            AS avg_rating,
           COUNT(DISTINCT CASE WHEN invoice_date >  DATE_SUB('${hivevar:cutoff}', 90)
                               THEN invoice_id END)                         AS orders_last_90d,
           COUNT(DISTINCT CASE WHEN invoice_date <= DATE_SUB('${hivevar:cutoff}', 90)
                                AND invoice_date >  DATE_SUB('${hivevar:cutoff}', 180)
                               THEN invoice_id END)                         AS orders_prev_90d
    FROM fact_sales
    WHERE invoice_date <= '${hivevar:cutoff}'
    GROUP BY customer_id
    HAVING MAX(invoice_date) > DATE_SUB('${hivevar:cutoff}', 180)
),
future AS (
    SELECT DISTINCT customer_id
    FROM fact_sales
    WHERE invoice_date >  '${hivevar:cutoff}'
      AND invoice_date <= '${hivevar:label_end}'
)
SELECT h.*,
       CASE WHEN f.customer_id IS NULL THEN 1 ELSE 0 END AS churned
FROM hist h LEFT JOIN future f ON h.customer_id = f.customer_id;

SELECT churned, COUNT(*) AS customers FROM churn_dataset GROUP BY churned;

-- ---------------------------------------------------------------------
-- Export the ML tables for the Python notebooks / scripts:
--   hive -e "USE retail_bda; SELECT * FROM churn_dataset" | tr '\t' ',' > churn_dataset.csv
--   hive -e "USE retail_bda; SELECT * FROM rfm_scores"    | tr '\t' ',' > rfm_scores.csv
-- ---------------------------------------------------------------------
