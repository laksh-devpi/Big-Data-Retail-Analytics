#!/usr/bin/env python3
"""
MapReduce job 1 (cleaning) - MAPPER
Emits every raw transaction line as the KEY, so that identical lines meet in
the same reducer and can be collapsed to one. Header and blank lines are
dropped here.  Hadoop Streaming splits on the first TAB: our CSV lines contain
no tabs, so the whole line becomes the key.
"""
import sys

for line in sys.stdin:
    line = line.rstrip("\n")
    if not line or line.startswith("invoice_id"):      # blank line or header
        continue
    print(f"{line}\t1")
