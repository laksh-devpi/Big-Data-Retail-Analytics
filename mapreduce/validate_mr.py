#!/usr/bin/env python3
"""Cross-check the MapReduce outputs against an independent pandas calculation."""
import os
import sys
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
data = os.path.join(here, "..", "data")
out = os.path.join(here, "..", "outputs", "mapreduce")

tx = pd.read_csv(os.path.join(data, "transactions.csv")).drop_duplicates()
prod = pd.read_csv(os.path.join(data, "products.csv"))
tx = tx.merge(prod[["product_id", "category"]], on="product_id")
ok = tx[tx.is_returned == 0]
failures = 0

# 1. cleaning
clean_rows = sum(1 for _ in open(os.path.join(out, "transactions_clean.csv")))
print(f"[clean] pandas rows={len(tx):,}  mapreduce rows={clean_rows:,}", "OK" if len(tx) == clean_rows else "MISMATCH")
failures += len(tx) != clean_rows

# 2. month x category
mr = pd.read_csv(os.path.join(out, "category_month_sales.tsv"), sep="\t", header=None,
                 names=["key", "val"])
mr[["revenue", "units", "lines"]] = mr.val.str.split(",", expand=True).astype(float)
mr[["month", "category"]] = mr.key.str.split("|", expand=True)
pdf = (ok.assign(month=ok.invoice_date.str[:7])
         .groupby(["month", "category"])
         .agg(revenue=("net_amount", "sum"), units=("quantity", "sum"), lines=("net_amount", "size"))
         .reset_index())
m = mr.merge(pdf, on=["month", "category"], suffixes=("_mr", "_pd"))
good = (len(m) == len(pdf) == len(mr)
        and (m.revenue_mr - m.revenue_pd).abs().max() < 0.05
        and (m.units_mr == m.units_pd).all() and (m.lines_mr == m.lines_pd).all())
print(f"[category-month] {len(mr)} groups, max revenue diff = {(m.revenue_mr - m.revenue_pd).abs().max():.4f}", "OK" if good else "MISMATCH")
failures += not good

# 3. RFM
r = pd.read_csv(os.path.join(out, "rfm_mapreduce.csv"), header=None,
                names=["customer_id", "recency", "frequency", "monetary"])
ref = pd.Timestamp("2026-12-01")
g = ok.assign(d=pd.to_datetime(ok.invoice_date)).groupby("customer_id").agg(
    recency=("d", lambda s: (ref - s.max()).days), frequency=("invoice_id", "nunique"),
    monetary=("net_amount", "sum")).reset_index()
m = r.merge(g, on="customer_id", suffixes=("_mr", "_pd"))
good = (len(m) == len(g) == len(r) and (m.recency_mr == m.recency_pd).all()
        and (m.frequency_mr == m.frequency_pd).all()
        and (m.monetary_mr - m.monetary_pd).abs().max() < 0.05)
print(f"[rfm] {len(r)} customers, max monetary diff = {(m.monetary_mr - m.monetary_pd).abs().max():.4f}", "OK" if good else "MISMATCH")
failures += not good
sys.exit(1 if failures else 0)
