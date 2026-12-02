-- =====================================================================
-- 01_create_tables.hql
-- Big Data Analytics for Retail Sales & Customer Behaviour Prediction
-- Creates the Hive database, raw (external) tables over the CSV files
-- stored in HDFS, and the optimised ORC fact table.
--
-- Run:  hive -f 01_create_tables.hql
-- =====================================================================

CREATE DATABASE IF NOT EXISTS retail_bda;
USE retail_bda;

-- ---------------------------------------------------------------------
-- 1. RAW layer : external tables pointing at the CSV folders in HDFS.
--    Dropping an external table never deletes the underlying files.
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS raw_customers;
CREATE EXTERNAL TABLE raw_customers (
    customer_id        STRING,
    age                INT,
    gender             STRING,
    city               STRING,
    region             STRING,
    signup_date        STRING,
    loyalty_member     INT,
    preferred_channel  STRING
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/user/${env:USER}/retail/raw/customers'
TBLPROPERTIES ('skip.header.line.count'='1');

DROP TABLE IF EXISTS raw_products;
CREATE EXTERNAL TABLE raw_products (
    product_id    STRING,
    product_name  STRING,
    category      STRING,
    unit_price    DOUBLE,
    cost_price    DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/user/${env:USER}/retail/raw/products'
TBLPROPERTIES ('skip.header.line.count'='1');

DROP TABLE IF EXISTS raw_transactions;
CREATE EXTERNAL TABLE raw_transactions (
    invoice_id     STRING,
    invoice_date   STRING,
    customer_id    STRING,
    product_id     STRING,
    quantity       INT,
    unit_price     DOUBLE,
    discount_pct   INT,
    net_amount     DOUBLE,
    channel        STRING,
    payment_mode   STRING,
    store_city     STRING,
    is_returned    INT,
    rating         INT            -- blank in the CSV => NULL
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/user/${env:USER}/retail/raw/transactions'
TBLPROPERTIES ('skip.header.line.count'='1');

-- ---------------------------------------------------------------------
-- 2. CURATED layer : cleaned, de-duplicated, partitioned ORC fact table.
--    Partitioning by year/month lets monthly queries scan only the
--    partitions they need (partition pruning). ORC gives columnar
--    storage + compression, which is far faster than scanning CSV.
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS fact_sales;
CREATE TABLE fact_sales (
    invoice_id     STRING,
    invoice_date   DATE,
    customer_id    STRING,
    product_id     STRING,
    quantity       INT,
    unit_price     DOUBLE,
    discount_pct   INT,
    net_amount     DOUBLE,
    channel        STRING,
    payment_mode   STRING,
    store_city     STRING,
    is_returned    INT,
    rating         INT
)
PARTITIONED BY (sale_year INT, sale_month INT)
STORED AS ORC
TBLPROPERTIES ('orc.compress'='SNAPPY');

DROP TABLE IF EXISTS dim_customer;
CREATE TABLE dim_customer STORED AS ORC AS
SELECT customer_id, age, gender, city, region,
       CAST(signup_date AS DATE) AS signup_date,
       loyalty_member, preferred_channel
FROM raw_customers;

DROP TABLE IF EXISTS dim_product;
CREATE TABLE dim_product STORED AS ORC AS
SELECT product_id, product_name, category, unit_price, cost_price
FROM raw_products;
