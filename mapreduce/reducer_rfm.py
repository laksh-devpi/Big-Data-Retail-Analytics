#!/usr/bin/env python3
"""
MapReduce job 3 (customer RFM) - REDUCER
For each customer computes
    recency   = days between the reference date and the last purchase
    frequency = number of DISTINCT invoices
    monetary  = total (non-returned) spend
Usage: reducer_rfm.py [REF_DATE]      (default 2026-12-01)
Output: customer_id,recency,frequency,monetary
"""
import sys
from datetime import date

ref = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2026, 12, 1)


def flush(cid, last, invoices, money):
    if cid is not None:
        print(f"{cid},{(ref - last).days},{len(invoices)},{money:.2f}")


cur, last, invoices, money = None, None, set(), 0.0
for line in sys.stdin:
    cid, val = line.rstrip("\n").split("\t", 1)
    d, inv, net = val.split(",")
    d = date.fromisoformat(d)
    if cid != cur:
        flush(cur, last, invoices, money)
        cur, last, invoices, money = cid, d, set(), 0.0
    last = max(last, d)
    invoices.add(inv)
    money += float(net)
flush(cur, last, invoices, money)
