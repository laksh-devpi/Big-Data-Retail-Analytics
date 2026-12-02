#!/usr/bin/env python3
"""
MapReduce job 2 (sales by month x category) - REDUCER
Sums revenue, units and line counts for each key (keys arrive sorted).
Output: key <TAB> revenue,units,lines
"""
import sys


def flush(key, rev, units, lines):
    if key is not None:
        print(f"{key}\t{rev:.2f},{units},{lines}")


cur, rev, units, lines = None, 0.0, 0, 0
for line in sys.stdin:
    key, val = line.rstrip("\n").split("\t", 1)
    r, u, n = val.split(",")
    if key != cur:
        flush(cur, rev, units, lines)
        cur, rev, units, lines = key, 0.0, 0, 0
    rev += float(r)
    units += int(u)
    lines += int(n)
flush(cur, rev, units, lines)
