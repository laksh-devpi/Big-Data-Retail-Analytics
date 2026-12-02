#!/usr/bin/env python3
"""
Synthetic Indian retail dataset generator
=========================================
Big Data Analytics Mini Project - Retail Sales & Customer Behaviour Prediction

Creates three CSV files that mimic the transaction logs of an omni-channel
retail chain (stores + website + mobile app):

    customers.csv      one row per customer
    products.csv       one row per product (catalogue)
    transactions.csv   one row per invoice line item (the "big" table)

The data is synthetic but built with realistic behaviour so that the analytics
(RFM segmentation, churn prediction, sales forecasting, market-basket analysis)
have real structure to discover:

    * four hidden customer types (loyal, regular, occasional, bargain-hunter)
    * festive-season (Oct-Nov) and sale-month seasonality, weekend uplift
    * customers that churn: purchase rate decays, returns rise and ratings fall
      during the ~75 days before they leave
    * product bundles bought together (e.g. phone + case + screen guard)
    * a few exact duplicate rows, to practise data cleaning

Usage:
    python generate_data.py --customers 4000 --seed 42 --out .
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

START = pd.Timestamp("2024-12-01")
END = pd.Timestamp("2026-11-30")
CUTOFF = pd.Timestamp("2026-08-31")          # used later for the churn split

CATALOG = {
    "Grocery": [
        ("Basmati Rice 5kg", 620), ("Atta 10kg", 450), ("Toor Dal 1kg", 160),
        ("Sunflower Oil 1L", 150), ("Tea Leaves 500g", 260), ("Coffee Powder 200g", 340),
        ("Sugar 5kg", 230), ("Salt 1kg", 25), ("Biscuits Pack", 40),
        ("Instant Noodles 5-Pack", 70), ("Packaged Milk 1L", 68), ("Butter 500g", 285),
        ("Paneer 200g", 95), ("Fresh Vegetables Combo", 180), ("Fruit Basket", 320),
        ("Namkeen Snack", 60), ("Breakfast Cereal", 240), ("Pasta 500g", 110),
        ("Pasta Sauce", 130), ("Mixed Spices Kit", 399)],
    "Electronics": [
        ("Smartphone", 18999), ("Wireless Earbuds", 1999), ("Phone Charger", 699),
        ("Power Bank", 1499), ("Bluetooth Speaker", 2499), ("Smart Watch", 3999),
        ("Laptop", 54999), ("Laptop Bag", 1299), ("Wireless Mouse", 599),
        ("Keyboard", 1199), ("LED TV 43 inch", 26999), ("Phone Case", 349),
        ("Tempered Glass", 199), ("Pen Drive 64GB", 549), ("Tablet", 14999)],
    "Fashion": [
        ("Men T-Shirt", 599), ("Women Kurti", 899), ("Jeans", 1799), ("Formal Shirt", 1299),
        ("Sneakers", 2499), ("Sandals", 799), ("Saree", 2999), ("Jacket", 2599),
        ("Backpack", 1199), ("Wrist Watch", 2199), ("Sunglasses", 999), ("Leather Belt", 499)],
    "Home & Kitchen": [
        ("Non-stick Pan", 899), ("Pressure Cooker", 1599), ("Mixer Grinder", 3299),
        ("Bedsheet Set", 1199), ("Cushion Covers", 499), ("Water Bottle", 399),
        ("Lunch Box", 449), ("Storage Containers", 699), ("Dinner Set", 2499),
        ("LED Bulb Pack", 399), ("Curtains", 1299), ("Cleaning Mop", 599)],
    "Beauty": [
        ("Face Wash", 249), ("Moisturiser", 349), ("Shampoo", 320), ("Conditioner", 299),
        ("Sunscreen", 399), ("Lipstick", 499), ("Perfume", 1299), ("Hair Oil", 210),
        ("Body Lotion", 360), ("Beard Trimmer", 1499)],
    "Sports": [
        ("Yoga Mat", 799), ("Dumbbells Set", 1999), ("Cricket Bat", 2299),
        ("Badminton Racket", 1099), ("Football", 699), ("Skipping Rope", 249),
        ("Protein Powder", 2499), ("Running Shoes", 2999)],
    "Books & Stationery": [
        ("Notebook Pack", 299), ("Pens Pack", 149), ("Novel", 399),
        ("Competitive Exam Guide", 699), ("Programming Book", 799), ("Diary", 249),
        ("Art Supplies Kit", 549)],
    "Toys": [
        ("Building Blocks", 899), ("Board Game", 799), ("Remote Control Car", 1499),
        ("Soft Toy", 499), ("Puzzle Set", 349), ("Doll House", 1999)],
}
CATS = list(CATALOG)

# Items that tend to be bought together (gives Apriori something real to find)
BUNDLES = [
    ["Smartphone", "Phone Case", "Tempered Glass"],
    ["Basmati Rice 5kg", "Toor Dal 1kg", "Sunflower Oil 1L"],
    ["Tea Leaves 500g", "Sugar 5kg", "Biscuits Pack"],
    ["Face Wash", "Moisturiser", "Sunscreen"],
    ["Laptop", "Laptop Bag", "Wireless Mouse"],
    ["Pasta 500g", "Pasta Sauce"],
    ["Notebook Pack", "Pens Pack"],
    ["Yoga Mat", "Dumbbells Set", "Protein Powder"],
    ["Shampoo", "Conditioner", "Hair Oil"],
    ["Bedsheet Set", "Cushion Covers", "Curtains"],
    ["Packaged Milk 1L", "Butter 500g", "Paneer 200g"],
    ["Wireless Earbuds", "Power Bank", "Phone Charger"],
    ["Men T-Shirt", "Jeans", "Sneakers"],
    ["Instant Noodles 5-Pack", "Namkeen Snack"],
    ["Atta 10kg", "Toor Dal 1kg", "Salt 1kg"],
]

CITIES = {  # city -> (region, population weight)
    "Delhi": ("North", .20), "Jaipur": ("North", .06), "Lucknow": ("North", .06),
    "Mumbai": ("West", .18), "Pune": ("West", .08), "Ahmedabad": ("West", .06),
    "Bengaluru": ("South", .14), "Hyderabad": ("South", .08), "Chennai": ("South", .06),
    "Kolkata": ("East", .08),
}

SEGMENTS = {
    # share of base, invoices per month, mean basket size, churn probability,
    # seasonality exponent, loyalty-programme probability
    "loyal":      dict(share=.15, rate=3.0, basket=4.2, churn=.10, seas=1.0, loy=.85),
    "regular":    dict(share=.35, rate=1.5, basket=3.2, churn=.25, seas=1.0, loy=.55),
    "occasional": dict(share=.30, rate=.55, basket=2.3, churn=.45, seas=1.0, loy=.25),
    "bargain":    dict(share=.20, rate=.70, basket=3.0, churn=.40, seas=2.4, loy=.30),
}

MONTH_MULT = np.array([.92, .88, .95, .95, 1.0, .93, 1.0, 1.10, 1.0, 1.35, 1.40, 1.20])
SALE_MONTHS = {1, 8, 10, 11, 12}
DISCOUNTS = np.array([0, 5, 10, 15, 20, 30])
DISC_P_SALE = np.array([.20, .15, .25, .20, .12, .08])
DISC_P_NORMAL = np.array([.55, .18, .14, .08, .04, .01])
PRE_CHURN_DAYS = 75


def build_products():
    rows, pid = [], 1
    for cat, items in CATALOG.items():
        for name, price in items:
            rows.append((f"P{pid:03d}", name, cat, float(price)))
            pid += 1
    return pd.DataFrame(rows, columns=["product_id", "product_name", "category", "unit_price"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--customers", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    n = args.customers

    # ------------------------------------------------------------------ products
    products = build_products()
    products["cost_price"] = (products.unit_price * rng.uniform(.60, .85, len(products))).round(2)
    P = len(products)
    cat_idx = products.category.map({c: i for i, c in enumerate(CATS)}).values
    price = products.unit_price.values
    name_to_idx = {nm: i for i, nm in enumerate(products.product_name)}
    pop = rng.lognormal(0, .6, P)
    for c in range(len(CATS)):                      # popularity sums to 1 inside a category
        m = cat_idx == c
        pop[m] /= pop[m].sum()
    bundle_idx = [[name_to_idx[x] for x in b] for b in BUNDLES]

    # ----------------------------------------------------------------- calendar
    days = pd.date_range(START, END)
    nd = len(days)
    wk = np.where(days.dayofweek >= 5, 1.25, 1.0)
    season = MONTH_MULT[days.month - 1]
    trend = np.linspace(1.0, 1.10, nd)
    seas_by_seg = {}
    for s, cfg in SEGMENTS.items():
        arr = season ** cfg["seas"]
        seas_by_seg[s] = arr / arr.mean()
    sale_day = np.isin(days.month, list(SALE_MONTHS))
    cutoff_day = (CUTOFF - START).days

    # ---------------------------------------------------------------- customers
    seg_names = list(SEGMENTS)
    seg = rng.choice(seg_names, size=n, p=[SEGMENTS[s]["share"] for s in seg_names])
    age = np.clip(rng.normal(34, 10, n), 18, 70).astype(int)
    gender = rng.choice(["Male", "Female", "Other"], size=n, p=[.48, .50, .02])
    city_names = list(CITIES)
    city = rng.choice(city_names, size=n, p=[CITIES[c][1] for c in city_names])
    existing = rng.random(n) < .35
    signup = np.where(
        existing,
        START - pd.to_timedelta(rng.integers(1, 540, n), unit="D"),
        START + pd.to_timedelta(rng.integers(0, (pd.Timestamp("2026-09-30") - START).days, n), unit="D"),
    )
    signup = pd.to_datetime(signup)
    loyalty = np.array([rng.random() < SEGMENTS[s]["loy"] for s in seg])
    channel_pref = rng.choice(["Store", "Online", "App"], size=n, p=[.45, .30, .25])

    # churn assignment
    churn_p = np.array([SEGMENTS[s]["churn"] for s in seg])
    churn_p = churn_p * np.where(loyalty, .6, 1.0) * np.where(channel_pref == "App", .85, 1.0)
    is_churner = rng.random(n) < churn_p
    churn_day = np.full(n, nd - 1)
    for i in np.where(is_churner)[0]:
        first = max((signup[i] - START).days, 0)
        lo = first + 60
        if lo >= nd - 2:
            lo = nd - 3
        if rng.random() < .5 or lo >= cutoff_day:     # leaves inside the final 3 months
            churn_day[i] = rng.integers(max(cutoff_day + 1, lo), nd)
        else:
            churn_day[i] = rng.integers(lo, cutoff_day + 1)

    # ------------------------------------------------------------ transactions
    rows = []          # tuples
    inv_key = 0
    cat_alpha = np.array([3.0, 1.0, 1.4, 1.4, 1.0, .7, .6, .5])
    young_boost = np.array([.8, 1.5, 1.4, .8, 1.0, 1.3, 1.0, .7])
    older_boost = np.array([1.3, .8, .8, 1.3, 1.0, .8, 1.2, 1.4])
    qty_choices = {
        "Grocery": ([1, 2, 3, 4, 5], [.45, .28, .15, .08, .04]),
        "Electronics": ([1, 2], [.93, .07]),
    }
    ret_base = {"Fashion": .07, "Electronics": .03}

    for ci in range(n):
        cfg = SEGMENTS[seg[ci]]
        d0 = max((signup[ci] - START).days, 0)
        d1 = churn_day[ci] if is_churner[ci] else nd - 1
        if d1 <= d0:
            continue
        idx = np.arange(d0, d1 + 1)
        rate = cfg["rate"] * rng.lognormal(0, .35)
        lam = np.zeros(nd)
        lam[idx] = rate / 30.4 * seas_by_seg[seg[ci]][idx] * wk[idx] * trend[idx]
        if is_churner[ci]:
            dec = np.clip((idx - (d1 - PRE_CHURN_DAYS)) / PRE_CHURN_DAYS, 0, 1)
            lam[idx] *= 1 - .7 * dec
        counts = rng.poisson(lam)
        inv_days = np.repeat(np.arange(nd), counts)
        if len(inv_days) == 0:
            continue

        tilt = young_boost if age[ci] < 30 else (older_boost if age[ci] > 45 else 1.0)
        pref = rng.dirichlet(cat_alpha * tilt * 2)
        pp = pref[cat_idx] * pop
        pp /= pp.sum()
        bw = np.array([pref[cat_idx[b]].mean() for b in bundle_idx])
        bw /= bw.sum()
        home_city = city[ci]

        for d in inv_days:
            inv_key += 1
            pre = bool(is_churner[ci] and d >= d1 - PRE_CHURN_DAYS)
            k = 1 + rng.poisson(cfg["basket"] - 1)
            items = []
            if rng.random() < .38:
                for p in bundle_idx[rng.choice(len(bundle_idx), p=bw)]:
                    if rng.random() < .9:
                        items.append(p)
            if len(items) < k:
                extra = rng.choice(P, size=k - len(items), replace=False, p=pp)
                items.extend(int(e) for e in extra)
            items = list(dict.fromkeys(items))

            chan = channel_pref[ci] if rng.random() < .7 else rng.choice(["Store", "Online", "App"])
            if chan == "Store":
                pay = rng.choice(["UPI", "Card", "Cash"], p=[.45, .30, .25])
            else:
                pay = rng.choice(["UPI", "Card", "NetBanking", "COD"], p=[.45, .30, .08, .17])
            tcity = home_city if rng.random() < .88 else rng.choice(city_names)
            sale = sale_day[d]
            if seg[ci] == "bargain" and rng.random() < .6:
                sale = True
            disc = int(rng.choice(DISCOUNTS, p=DISC_P_SALE if sale else DISC_P_NORMAL))
            rating = ""
            if rng.random() < .35:
                mu = 2.8 if pre else 4.1
                rating = int(np.clip(round(rng.normal(mu, .9)), 1, 5))

            for p in items:
                cat = CATS[cat_idx[p]]
                if cat in qty_choices:
                    vals, probs = qty_choices[cat]
                    q = int(rng.choice(vals, p=probs))
                else:
                    q = int(rng.choice([1, 2, 3], p=[.7, .22, .08]))
                if rng.random() < .0005:
                    q = int(rng.integers(20, 51))              # bulk / outlier order
                pr = ret_base.get(cat, .015) * (1.8 if pre else 1.0)
                ret = int(rng.random() < pr)
                net = round(q * price[p] * (1 - disc / 100), 2)
                rows.append((inv_key, int(d), f"C{ci + 1:05d}", products.product_id[p], q,
                             price[p], disc, net, chan, pay, tcity, ret, rating))

    tx = pd.DataFrame(rows, columns=[
        "inv_key", "day", "customer_id", "product_id", "quantity", "unit_price",
        "discount_pct", "net_amount", "channel", "payment_mode", "store_city",
        "is_returned", "rating"])
    tx = tx.sort_values(["day", "inv_key"], kind="stable").reset_index(drop=True)
    tx["invoice_id"] = "INV" + pd.Series(pd.factorize(tx.inv_key)[0] + 1).astype(str).str.zfill(7)
    tx["invoice_date"] = START + pd.to_timedelta(tx.day, unit="D")
    tx["invoice_date"] = tx.invoice_date.dt.strftime("%Y-%m-%d")

    # inject exact duplicate rows (data-quality problem to be cleaned later)
    dup = tx.sample(frac=.002, random_state=args.seed)
    tx = pd.concat([tx, dup]).sort_index(kind="stable").reset_index(drop=True)

    tx = tx[["invoice_id", "invoice_date", "customer_id", "product_id", "quantity",
             "unit_price", "discount_pct", "net_amount", "channel", "payment_mode",
             "store_city", "is_returned", "rating"]]

    customers = pd.DataFrame({
        "customer_id": [f"C{i + 1:05d}" for i in range(n)],
        "age": age, "gender": gender, "city": city,
        "region": [CITIES[c][0] for c in city],
        "signup_date": signup.strftime("%Y-%m-%d"),
        "loyalty_member": loyalty.astype(int),
        "preferred_channel": channel_pref,
    })

    os.makedirs(args.out, exist_ok=True)
    customers.to_csv(os.path.join(args.out, "customers.csv"), index=False)
    products.to_csv(os.path.join(args.out, "products.csv"), index=False)
    tx.to_csv(os.path.join(args.out, "transactions.csv"), index=False)

    print(f"customers   : {len(customers):>9,}")
    print(f"products    : {len(products):>9,}")
    print(f"invoices    : {tx.invoice_id.nunique():>9,}")
    print(f"line items  : {len(tx):>9,}  (incl. {len(dup)} injected duplicates)")
    print(f"buying cust.: {tx.customer_id.nunique():>9,}")
    print(f"date range  : {tx.invoice_date.min()} -> {tx.invoice_date.max()}")
    print(f"gross sales : Rs {tx.net_amount.sum():,.0f}")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
