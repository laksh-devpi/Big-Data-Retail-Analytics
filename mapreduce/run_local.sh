#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Runs the three MapReduce (Hadoop Streaming) jobs on a laptop WITHOUT Hadoop.
# The Unix pipeline  cat | mapper | sort | reducer  is exactly what Hadoop does:
#   map  ->  shuffle & sort by key  ->  reduce
# Use this to develop/debug, then run_hadoop.sh on a real cluster.
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")"
DATA=../data
OUT=../outputs/mapreduce
mkdir -p "$OUT"
export LC_ALL=C                              # Hadoop sorts keys bytewise
shuffle() { sort -t "$(printf '\t')" -k1,1; }   # the shuffle & sort phase
cp "$DATA/products.csv" ./products.csv       # stands in for the distributed cache

echo "[1/3] Cleaning (de-duplicate + validate) ..."
cat "$DATA/transactions.csv" | python3 mapper_dedup.py | shuffle \
    | python3 reducer_dedup.py > "$OUT/transactions_clean.csv"

echo "[2/3] Revenue by month x category ..."
cat "$OUT/transactions_clean.csv" | python3 mapper_category_sales.py | shuffle \
    | python3 reducer_sum.py > "$OUT/category_month_sales.tsv"

echo "[3/3] Customer RFM ..."
cat "$OUT/transactions_clean.csv" | python3 mapper_rfm.py | shuffle \
    | python3 reducer_rfm.py 2026-12-01 > "$OUT/rfm_mapreduce.csv"

rm -f ./products.csv
wc -l "$DATA/transactions.csv" "$OUT/transactions_clean.csv" \
      "$OUT/category_month_sales.tsv" "$OUT/rfm_mapreduce.csv"
