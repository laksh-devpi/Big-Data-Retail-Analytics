#!/usr/bin/env python3
"""
MapReduce job 2 (sales by month x category) - MAPPER
Map-side join: products.csv is shipped to every mapper (Hadoop distributed
cache, `-files products.csv`) and loaded into a dict, so each transaction line
can be tagged with its category without a shuffle-heavy reduce-side join.

key   = YYYY-MM|category
value = net_amount,quantity,1
Returned lines are ignored (they are not real revenue).
"""
import csv
import sys

category = {}
with open("products.csv", newline="") as fh:
    for row in csv.DictReader(fh):
        category[row["product_id"]] = row["category"]

for line in sys.stdin:
    cols = line.rstrip("\n").split(",")
    if len(cols) != 13 or cols[0] == "invoice_id":
        continue
    try:
        net, qty, returned = float(cols[7]), int(cols[4]), int(cols[11])
    except ValueError:
        sys.stderr.write("reporter:counter:retail,malformed_rows,1\n")
        continue
    if returned == 1:
        continue
    cat = category.get(cols[3], "Unknown")
    print(f"{cols[1][:7]}|{cat}\t{net},{qty},1")
