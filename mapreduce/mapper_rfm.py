#!/usr/bin/env python3
"""
MapReduce job 3 (customer RFM) - MAPPER
key   = customer_id
value = invoice_date,invoice_id,net_amount   (returned lines are skipped)
"""
import sys

for line in sys.stdin:
    cols = line.rstrip("\n").split(",")
    if len(cols) != 13 or cols[0] == "invoice_id":
        continue
    try:
        net = float(cols[7])
        returned = int(cols[11])
    except ValueError:
        sys.stderr.write("reporter:counter:retail,malformed_rows,1\n")
        continue
    if returned == 1:
        continue
    print(f"{cols[2]}\t{cols[1]},{cols[0]},{net}")
