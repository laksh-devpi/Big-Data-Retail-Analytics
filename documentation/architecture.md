# System Architecture

## End-to-end flow

1. **Data source:** synthetic retail customers, products and transaction CSV files under `data/`.
2. **Preparation:** data generation and cleaning; the MapReduce folder contains mapper/reducer programs for deduplication, category sales and RFM aggregation.
3. **Big Data layer:** `mapreduce/run_local.sh` demonstrates the mapper → sort → reducer pattern locally. `mapreduce/run_hadoop.sh` is intended for a configured Hadoop Streaming cluster.
4. **Warehouse layer:** `hive/` contains HiveQL scripts for creating tables, loading data and running analytical queries. A working Hive service is required.
5. **Analytics layer:** `analytics/run_all.py` runs EDA, RFM/K-Means segmentation, churn modelling, forecasting and Apriori analysis.
6. **Presentation layer:** `app.py` reads the generated CSV/JSON outputs and presents interactive charts, filters, tables and downloads through Streamlit.

## Important execution distinction

The local MapReduce shell pipeline is a local simulation of the MapReduce data flow; it is not a distributed Hadoop job. HDFS and Hive scripts require a configured Hadoop/Hive environment. The dashboard can run on Windows using the local CSV and pre-generated analytics outputs without a Hadoop cluster.
