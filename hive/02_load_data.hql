-- =====================================================================
-- 02_load_data.hql
-- Moves raw CSV data into the curated, partitioned ORC fact table.
--
-- Before running, copy the CSVs into HDFS (see ../run_pipeline.md):
--   hdfs dfs -mkdir -p /user/$USER/retail/raw/{customers,products,transactions}
--   hdfs dfs -put data/customers.csv    /user/$USER/retail/raw/customers/
--   hdfs dfs -put data/products.csv     /user/$USER/retail/raw/products/
--   hdfs dfs -put data/transactions.csv /user/$USER/retail/raw/transactions/
--
-- Run:  hive -f 02_load_data.hql
-- =====================================================================
USE retail_bda;

SET hive.exec.dynamic.partition=true;
SET hive.exec.dynamic.partition.mode=nonstrict;
SET hive.exec.max.dynamic.partitions=200;

-- SELECT DISTINCT removes the exact duplicate rows that were injected into
-- the raw log (the same job is done with MapReduce in ../mapreduce/).
-- Rows with a NULL key or a non-positive quantity are rejected.
INSERT OVERWRITE TABLE fact_sales PARTITION (sale_year, sale_month)
SELECT DISTINCT
       invoice_id,
       CAST(invoice_date AS DATE),
       customer_id,
       product_id,
       quantity,
       unit_price,
       discount_pct,
       net_amount,
       channel,
       payment_mode,
       store_city,
       is_returned,
       rating,
       YEAR(CAST(invoice_date AS DATE))  AS sale_year,
       MONTH(CAST(invoice_date AS DATE)) AS sale_month
FROM raw_transactions
WHERE invoice_id  IS NOT NULL
  AND customer_id IS NOT NULL
  AND product_id  IS NOT NULL
  AND quantity    > 0;

ANALYZE TABLE fact_sales PARTITION (sale_year, sale_month) COMPUTE STATISTICS;

-- Sanity checks
SELECT COUNT(*) AS raw_rows FROM raw_transactions;
SELECT COUNT(*) AS clean_rows FROM fact_sales;
SHOW PARTITIONS fact_sales;
