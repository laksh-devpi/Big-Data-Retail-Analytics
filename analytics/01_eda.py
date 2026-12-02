#!/usr/bin/env python3
"""Step 1 - Data cleaning, KPIs and exploratory data analysis."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import *

raw = pd.read_csv(os.path.join(DATA, "transactions.csv"))
tx = load_transactions()
cust = load_customers()
ok = tx[tx.is_returned == 0].copy()

# ----------------------------------------------------------------- KPIs
inv = ok.groupby("invoice_id").agg(value=("net_amount", "sum"), items=("quantity", "size"))
per_cust = ok.groupby("customer_id").invoice_id.nunique()
kpi = {
    "raw_rows": len(raw),
    "duplicate_rows_removed": len(raw) - len(tx),
    "clean_rows": len(tx),
    "invoices": tx.invoice_id.nunique(),
    "customers_registered": len(cust),
    "customers_who_bought": tx.customer_id.nunique(),
    "products": tx.product_id.nunique(),
    "date_from": str(tx.invoice_date.min().date()),
    "date_to": str(tx.invoice_date.max().date()),
    "net_revenue": ok.net_amount.sum(),
    "gross_profit": ok.profit.sum(),
    "margin_pct": 100 * ok.profit.sum() / ok.net_amount.sum(),
    "avg_order_value": inv.value.mean(),
    "median_order_value": inv.value.median(),
    "avg_items_per_invoice": inv["items"].mean(),
    "return_rate_pct": 100 * tx.is_returned.mean(),
    "rating_coverage_pct": 100 * tx.drop_duplicates("invoice_id").rating.notna().mean(),
    "avg_rating": tx.drop_duplicates("invoice_id").rating.mean(),
    "repeat_customer_pct": 100 * (per_cust >= 2).mean(),
    "bulk_lines_qty_gt_10": int((tx.quantity > 10).sum()),
    "bulk_revenue_share_pct": 100 * ok[ok.quantity > 10].net_amount.sum() / ok.net_amount.sum(),
}
write_json(kpi, "eda_kpis.json")
for k, v in kpi.items():
    print(f"{k:28s} {v:,.2f}" if isinstance(v, float) else f"{k:28s} {v}")

# -------------------------------------------------------------- tables
ok["month"] = ok.invoice_date.dt.to_period("M")
monthly = ok.groupby("month").agg(revenue=("net_amount", "sum"), invoices=("invoice_id", "nunique"),
                                  customers=("customer_id", "nunique")).reset_index()
monthly["aov"] = monthly.revenue / monthly.invoices
monthly["mom_growth_pct"] = monthly.revenue.pct_change() * 100
monthly["month"] = monthly.month.astype(str)
monthly.round(2).to_csv(os.path.join(OUT, "monthly_summary.csv"), index=False)

cat = ok.groupby("category").agg(revenue=("net_amount", "sum"), units=("quantity", "sum"),
                                 profit=("profit", "sum")).reset_index()
cat["margin_pct"] = 100 * cat.profit / cat.revenue
cat["revenue_share_pct"] = 100 * cat.revenue / cat.revenue.sum()
cat = cat.sort_values("revenue", ascending=False)
cat.round(2).to_csv(os.path.join(OUT, "category_summary.csv"), index=False)

top = (ok.groupby(["product_name", "category"]).agg(revenue=("net_amount", "sum"), units=("quantity", "sum"))
         .reset_index().sort_values("revenue", ascending=False).head(10))
top.round(2).to_csv(os.path.join(OUT, "top_products.csv"), index=False)

ret = tx.groupby("category").is_returned.mean().mul(100).sort_values(ascending=False)
ret.round(2).to_csv(os.path.join(OUT, "return_rate_by_category.csv"))

city = ok.merge(cust[["customer_id", "city", "region"]], on="customer_id")
city_s = city.groupby(["region", "city"]).agg(revenue=("net_amount", "sum"),
                                              customers=("customer_id", "nunique")).reset_index()
city_s["revenue_per_customer"] = city_s.revenue / city_s.customers
city_s = city_s.sort_values("revenue", ascending=False)
city_s.round(2).to_csv(os.path.join(OUT, "city_summary.csv"), index=False)

# ---------------------------------------------------------------- figures
# 1. Monthly revenue
fig, ax = plt.subplots(figsize=(9, 4))
m = monthly.copy()
x = np.arange(len(m))
colors = [ORANGE if mm[-2:] in ("10", "11") else BLUE for mm in m.month]
ax.bar(x, m.revenue / 1e7, color=colors, width=.75)
ax.set_xticks(x[::2]); ax.set_xticklabels(m.month[::2], rotation=45, ha="right")
ax.set_ylabel("Net revenue (Rs crore)")
ax.set_title("Monthly net revenue (festive months Oct-Nov highlighted)")
ax.grid(axis="x", visible=False)
savefig("fig01_monthly_revenue.png")

# 2. Category revenue and margin
fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.3, 1]})
c = cat.sort_values("revenue")
axes[0].barh(c.category, c.revenue / 1e7, color=BLUE)
axes[0].set_xlabel("Net revenue (Rs crore)"); axes[0].set_title("Revenue by category")
axes[0].grid(axis="y", visible=False)
axes[1].barh(c.category, c.margin_pct, color=GREEN)
axes[1].set_xlabel("Gross margin (%)"); axes[1].set_title("Margin by category")
axes[1].set_yticklabels([]); axes[1].grid(axis="y", visible=False)
plt.tight_layout()
savefig("fig02_category_revenue_margin.png")

# 3. Channel x payment mode
cp = (tx.drop_duplicates("invoice_id").groupby(["channel", "payment_mode"]).size()
        .unstack(fill_value=0))
cp = cp.div(cp.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(7, 3.6))
cp.plot(kind="bar", stacked=True, ax=ax, color=PALETTE[:cp.shape[1]], width=.6)
ax.set_ylabel("% of invoices"); ax.set_xlabel(""); ax.set_title("Payment mode by sales channel")
ax.legend(title="", ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12))
plt.xticks(rotation=0); ax.grid(axis="x", visible=False)
savefig("fig03_channel_payment.png")

# 4. Day-of-week pattern
dow = ok.groupby([ok.invoice_date.dt.dayofweek, ok.invoice_date.dt.date]).net_amount.sum()
dow = dow.groupby(level=0).mean() / 1e5
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], dow.values,
       color=[BLUE] * 5 + [ORANGE] * 2)
ax.set_ylabel("Avg daily revenue (Rs lakh)"); ax.set_title("Weekend uplift in daily sales")
ax.grid(axis="x", visible=False)
savefig("fig04_day_of_week.png")

# 5. City revenue
fig, ax = plt.subplots(figsize=(7, 4))
cs = city_s.sort_values("revenue")
ax.barh(cs.city, cs.revenue / 1e7, color=BLUE)
ax.set_xlabel("Net revenue (Rs crore)"); ax.set_title("Revenue by customer city")
ax.grid(axis="y", visible=False)
savefig("fig05_city_revenue.png")

# 6. Discount depth vs units per line
d = ok.groupby("discount_pct").agg(avg_qty=("quantity", "mean"), lines=("quantity", "size"))
print("\nDiscount vs qty:\n", d.round(3))
print("\nTop products:\n", top.round(0).to_string(index=False))
print("\nCategory:\n", cat.round(1).to_string(index=False))
print("\nReturn rate by category:\n", ret.round(2))
