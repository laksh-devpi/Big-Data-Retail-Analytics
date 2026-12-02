# Presentation Plan and Viva Preparation

## Suggested 12-slide presentation

1. **Title slide** — project title, student name, roll number, guide, department and academic year.
2. **Problem statement** — retail transaction data is large and contains patterns useful for sales, retention and cross-selling decisions.
3. **Objectives** — scalable processing demonstration, data cleaning, customer segmentation, churn prediction, sales forecasting and basket analysis.
4. **Technology stack** — Python, Hadoop MapReduce, Hive, pandas, scikit-learn, Streamlit and Plotly. Clarify which components are local demonstrations and which require a cluster.
5. **Dataset** — synthetic dataset; 347,192 raw transaction rows, 693 duplicate rows removed, 346,499 cleaned rows, 4,000 registered customers, 90 products and 24 months of transactions.
6. **System architecture** — CSV ingestion → cleaning → MapReduce → Hive warehouse layer → Python analytics/ML → Streamlit dashboard.
7. **Big Data processing** — explain mapper, shuffle/sort and reducer; show the local validation output. State honestly that the local shell pipeline is not a distributed cluster.
8. **Sales analytics** — revenue trend, category contribution, city/channel/payment analysis.
9. **Customer analytics** — RFM features, K-Means, four segments and business meaning.
10. **Predictive analytics** — churn classification and weekly sales forecast; report evaluation metrics from the latest generated output files.
11. **Market basket analysis** — support, confidence and lift; show selected product association rules.
12. **Conclusion and future scope** — business recommendations, limitations of synthetic data, live Hadoop/Hive deployment and possible Spark/Kafka extensions.

## Suggested live demonstration order

1. Open the project folder in VS Code.
2. Start the dashboard with `run_dashboard.bat` (or the commands in README.md).
3. Show Executive Overview and Sales Analytics.
4. Show Customer Behaviour and explain Recency, Frequency and Monetary value.
5. Show Churn Prediction, Sales Forecasting and Market Basket Analysis.
6. Open Big Data Pipeline and explain the difference between the local MapReduce demonstration and a real Hadoop cluster.
7. If asked to demonstrate processing, show `mapreduce/run_local.sh` in WSL/Linux and `python mapreduce/validate_mr.py`.

## Viva questions and short answers

**1. What is Big Data?**  
Data whose volume, velocity, variety and/or complexity make traditional processing approaches inadequate for the task.

**2. What are the Vs of Big Data?**  
Commonly Volume, Velocity, Variety, Veracity and Value.

**3. What is Hadoop?**  
An ecosystem for distributed storage and processing of large datasets. Its core components include HDFS and MapReduce.

**4. What is HDFS?**  
Hadoop Distributed File System; it stores files across cluster nodes using blocks and replication for fault tolerance.

**5. Explain MapReduce.**  
The Mapper transforms input records into intermediate key-value pairs. The shuffle/sort phase groups keys, and the Reducer aggregates values for each key.

**6. What does this project do with MapReduce?**  
It includes jobs for duplicate removal/validation, category-month sales aggregation and customer RFM aggregation.

**7. Is the local shell pipeline a Hadoop cluster?**  
No. It locally demonstrates mapper → sort/shuffle → reducer. Actual distributed execution requires a configured Hadoop cluster and Hadoop Streaming.

**8. What is Apache Hive?**  
A data warehouse system that provides an SQL-like language (HiveQL) for querying data stored in Hadoop-compatible storage.

**9. What is an ETL process?**  
Extract data from sources, transform/clean it, and load it into a target analytical store.

**10. What is RFM analysis?**  
Recency measures how recently a customer purchased, Frequency measures purchase frequency, and Monetary measures spending.

**11. Why use K-Means?**  
It groups customers with similar numerical behaviour. The algorithm assigns points to k centroids and iteratively updates those centroids.

**12. What is customer churn?**  
A customer becoming inactive or stopping purchases according to a defined business rule. This project uses a time-window-based label described in its report/code.

**13. What is ROC-AUC?**  
A measure of how well a classifier ranks positive cases above negative cases across classification thresholds; 0.5 is random ranking and 1.0 is perfect ranking.

**14. What is sales forecasting?**  
Using historical sales patterns and model features to estimate future sales.

**15. What is Apriori?**  
An association-rule mining algorithm that finds frequent itemsets and uses them to derive product associations.

**16. Explain support, confidence and lift.**  
Support is the share of baskets containing an itemset; confidence is the conditional probability of the consequent given the antecedent; lift compares that confidence with the consequent's baseline frequency.

**17. Why is the dataset synthetic?**  
To make the project reproducible without exposing private commercial customer data. Results demonstrate the workflow and should not be treated as real-market findings.

**18. What are the limitations?**  
Synthetic data, single-machine local testing, no cluster benchmark, and Hive scripts require validation on a live Hive service.

**19. Why use Streamlit?**  
It allows a Python-based interactive dashboard to be built quickly without developing a separate frontend framework.

**20. What would you improve next?**  
Run jobs on a real Hadoop/Hive cluster, use larger real or approved datasets, add Spark for scalable iterative analytics and Kafka for streaming ingestion.

## Before submission

- Replace every student/guide/institution placeholder in the Word report.
- Recheck the report's tables and figure references against the latest output files.
- Run the dashboard on the same laptop that will be used for the viva.
- Do not claim live Hadoop/HDFS/Hive execution unless you have performed and captured that execution.
- Keep the synthetic-data and local-cluster limitations in the report and presentation.
