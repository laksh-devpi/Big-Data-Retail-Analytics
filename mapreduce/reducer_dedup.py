#!/usr/bin/env python3
"""
MapReduce job 1 (cleaning) - REDUCER
Input arrives sorted by key, so duplicates are adjacent; print each key once.
Also drops lines that do not have exactly 13 columns or a non-positive
quantity (basic data validation).
"""
import sys

prev = None
for line in sys.stdin:
    key = line.rstrip("\n").split("\t", 1)[0]
    if key == prev:
        continue
    prev = key
    cols = key.split(",")
    if len(cols) != 13:
        sys.stderr.write("reporter:counter:retail,malformed_rows,1\n")
        continue
    try:
        if int(cols[4]) <= 0:
            sys.stderr.write("reporter:counter:retail,bad_quantity,1\n")
            continue
    except ValueError:
        sys.stderr.write("reporter:counter:retail,malformed_rows,1\n")
        continue
    print(key)
