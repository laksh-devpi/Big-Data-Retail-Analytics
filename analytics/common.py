"""Shared helpers for the analytics scripts."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
for _d in (OUT, FIG):
    os.makedirs(_d, exist_ok=True)

# Project-wide dates (must match the Hive variables in hive/03_analysis_queries.hql)
REF_DATE = pd.Timestamp("2026-12-01")      # snapshot date for RFM recency
CUTOFF = pd.Timestamp("2026-08-31")        # end of churn observation window
LABEL_END = pd.Timestamp("2026-11-30")     # end of churn label window
RANDOM_STATE = 42

BLUE, ORANGE, GREEN, PURPLE, RED, GREY = "#2F5D8C", "#E07A3F", "#4C9F70", "#8E5BA6", "#C0443A", "#7F8C8D"
PALETTE = [BLUE, ORANGE, GREEN, PURPLE, RED, GREY, "#C9A227", "#2A9D8F"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .6,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.prop_cycle": plt.cycler(color=PALETTE),
    "legend.frameon": False,
})


def load_transactions(with_products=True):
    """Load + clean the transaction log (drops exact duplicates, parses dates)."""
    tx = pd.read_csv(os.path.join(DATA, "transactions.csv"))
    tx = tx.drop_duplicates().reset_index(drop=True)
    tx["invoice_date"] = pd.to_datetime(tx["invoice_date"])
    if with_products:
        prod = pd.read_csv(os.path.join(DATA, "products.csv"))
        tx = tx.merge(prod[["product_id", "product_name", "category", "cost_price"]],
                      on="product_id", how="left")
        tx["profit"] = tx["net_amount"] - tx["quantity"] * tx["cost_price"]
    return tx


def load_customers():
    c = pd.read_csv(os.path.join(DATA, "customers.csv"))
    c["signup_date"] = pd.to_datetime(c["signup_date"])
    return c


def savefig(name):
    path = os.path.join(FIG, name)
    plt.savefig(path)
    plt.close()
    return path


def write_json(obj, name):
    with open(os.path.join(OUT, name), "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def inr(x):
    """Format a rupee amount in Indian crore / lakh units."""
    if abs(x) >= 1e7:
        return f"Rs {x / 1e7:,.2f} Cr"
    if abs(x) >= 1e5:
        return f"Rs {x / 1e5:,.2f} L"
    return f"Rs {x:,.0f}"
