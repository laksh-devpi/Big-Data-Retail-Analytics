#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Runs the same three jobs on a real Hadoop cluster using Hadoop Streaming.
# Prerequisites: HADOOP_HOME set, HDFS + YARN running, python3 on every node.
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")"
STREAMING_JAR=$(ls "$HADOOP_HOME"/share/hadoop/tools/lib/hadoop-streaming-*.jar | head -1)
BASE=/user/$USER/retail
DATA=../data

hdfs dfs -mkdir -p $BASE/raw/transactions $BASE/raw/products $BASE/raw/customers
hdfs dfs -put -f $DATA/transactions.csv $BASE/raw/transactions/
hdfs dfs -put -f $DATA/products.csv     $BASE/raw/products/
hdfs dfs -put -f $DATA/customers.csv    $BASE/raw/customers/
hdfs dfs -rm -r -f $BASE/mr_clean $BASE/mr_category $BASE/mr_rfm

# Job 1: clean ---------------------------------------------------------------
hadoop jar "$STREAMING_JAR" \
  -files mapper_dedup.py,reducer_dedup.py \
  -mapper  "python3 mapper_dedup.py" \
  -reducer "python3 reducer_dedup.py" \
  -input   $BASE/raw/transactions -output $BASE/mr_clean

# Job 2: month x category (map-side join with products.csv) -------------------
hadoop jar "$STREAMING_JAR" \
  -files mapper_category_sales.py,reducer_sum.py,$DATA/products.csv \
  -mapper  "python3 mapper_category_sales.py" \
  -reducer "python3 reducer_sum.py" \
  -combiner "python3 reducer_sum.py" \
  -input   $BASE/mr_clean -output $BASE/mr_category

# Job 3: customer RFM ---------------------------------------------------------
hadoop jar "$STREAMING_JAR" \
  -files mapper_rfm.py,reducer_rfm.py \
  -mapper  "python3 mapper_rfm.py" \
  -reducer "python3 reducer_rfm.py 2026-12-01" \
  -input   $BASE/mr_clean -output $BASE/mr_rfm

mkdir -p ../outputs/mapreduce
hdfs dfs -cat $BASE/mr_category/part-* > ../outputs/mapreduce/category_month_sales.tsv
hdfs dfs -cat $BASE/mr_rfm/part-*      > ../outputs/mapreduce/rfm_mapreduce.csv
echo "Done. Results copied to outputs/mapreduce/"
