# Big Data Analytics for Retail Sales and Customer Behaviour Prediction

**Academic level:** MCA Semester III mini project  
**Core stack:** Python, Hadoop MapReduce (Streaming scripts), HiveQL, pandas, scikit-learn  
**Dashboard:** Streamlit + Plotly

## What the project does

- Generates retail customer, product and transaction datasets.
- Demonstrates mapper/reducer processing for deduplication, category sales and RFM aggregation.
- Includes HiveQL scripts for a retail warehouse and analytical queries.
- Performs EDA, RFM customer segmentation with K-Means, churn prediction, sales forecasting and Apriori market-basket analysis.
- Presents existing results in an interactive dashboard with charts, tables, filters, CSV upload exploration and downloads.

## Quick start on Windows 10/11

1. Install Python 3.10 or newer from the official Python website. During setup, enable **Add Python to PATH**.
2. Extract the complete ZIP folder to a location such as `Documents\retail_bda_project`.
3. Double-click `run_dashboard.bat`. It creates `.venv`, installs the Python dependencies and starts the dashboard.
4. Open the local address shown in the terminal (normally `http://localhost:8501`).

The dashboard uses the included CSV and analytical output files. You do **not** need Hadoop or Hive just to run the dashboard.

## Run from Visual Studio Code

1. Open VS Code → **File → Open Folder** → select `retail_bda_project`.
2. Open **Terminal → New Terminal**.
3. Run:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, use Command Prompt and run `.venv\Scripts\activate.bat`, or launch `run_dashboard.bat`.

## Re-run the analytics

To regenerate the sample data and analytics outputs on Windows, run `run_analytics.bat`, or execute the following in an activated virtual environment:

```powershell
python data\generate_data.py --customers 4000 --seed 42 --out data
python analytics\run_all.py
```

Then restart or refresh the dashboard. The included generated dataset is already present, so this step is optional for the first demonstration.

## Local MapReduce demonstration

The `mapreduce/run_local.sh` script uses Unix shell utilities (`cat`, `sort`) and Python mapper/reducer programs. It is intended for Linux, macOS or WSL. On Windows, use WSL for this demonstration. A successful local run demonstrates the mapper/sort/reducer pattern, **not** a distributed Hadoop cluster.

## Hadoop and Hive execution

The scripts in `mapreduce/run_hadoop.sh` and `hive/` are intended for a configured Hadoop Streaming/Hive environment. They have not been validated against a live cluster as part of this package. Do not claim that the project ran on a live HDFS/Hadoop/Hive cluster unless you execute and verify it in that environment.

## Dashboard pages

- Executive Overview
- Sales Analytics
- Customer Behaviour / RFM Segments
- Churn Prediction
- Sales Forecasting
- Market Basket Analysis
- Big Data Pipeline and existing figures
- Explore / Upload Data

## Folder guide

- `app.py` — Streamlit dashboard
- `data/` — source datasets and generator
- `mapreduce/` — mapper/reducer scripts and execution helpers
- `hive/` — HiveQL warehouse scripts
- `analytics/` — Python analytics and ML pipeline
- `outputs/` — generated CSV/JSON results and figures
- `report/` — academic Word report
- `documentation/` — architecture and project notes

## Notes

- The bundled dataset is synthetic and intended for academic demonstration, not a representation of an actual retailer.
- Dashboard results are based on the CSV/JSON files in `outputs/`. Re-run the analytics pipeline after replacing source data if you want refreshed model outputs.
- Update the report's student name, roll number, guide and institution placeholders before submission.
