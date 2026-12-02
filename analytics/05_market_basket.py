#!/usr/bin/env python3
"""
Step 5 - Market-basket analysis (Apriori implemented from scratch with NumPy).

Basket = all products on one invoice (returned lines excluded).
    support(A)         = share of baskets containing A
    confidence(A -> B) = P(B in basket | A in basket)
    lift(A -> B)       = confidence / support(B)      (> 1 : bought together more than by chance)
"""
import sys
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import *

MIN_SUPPORT, MIN_CONF, MIN_LIFT, MAX_LEN = 0.005, 0.30, 1.5, 3

tx = load_transactions()
ok = tx[tx.is_returned == 0]
names = ok.drop_duplicates("product_id").set_index("product_id").product_name.to_dict()

inv_codes, inv_index = pd.factorize(ok.invoice_id)
prod_codes, prod_index = pd.factorize(ok.product_id)
M = np.zeros((len(inv_index), len(prod_index)), dtype=bool)
M[inv_codes, prod_codes] = True
N = M.shape[0]
print(f"Baskets: {N:,} | items: {M.shape[1]} | avg basket size: {M.sum() / N:.2f}")

# ------------------------------------------------------------------ Apriori
min_count = int(np.ceil(MIN_SUPPORT * N))
freq = {}                                                  # itemset (tuple of column idx) -> count
singles = M.sum(axis=0)
level = [(j,) for j in range(M.shape[1]) if singles[j] >= min_count]
for it in level:
    freq[it] = int(singles[it[0]])
print(f"L1: {len(level)} frequent items")

k = 2
while level and k <= MAX_LEN:
    prev = set(level)
    cands = set()
    for a in level:
        for b in level:
            if a[:-1] == b[:-1] and a[-1] < b[-1]:
                c = a + (b[-1],)
                # Apriori property: every (k-1)-subset must itself be frequent
                if all(s in prev for s in combinations(c, k - 1)):
                    cands.add(c)
    level = []
    for c in sorted(cands):
        cnt = int(np.logical_and.reduce(M[:, list(c)], axis=1).sum())
        if cnt >= min_count:
            freq[c] = cnt
            level.append(c)
    print(f"L{k}: {len(level)} frequent itemsets")
    k += 1

# -------------------------------------------------------------------- rules
rules = []
for itemset, cnt in freq.items():
    if len(itemset) < 2:
        continue
    for r in range(1, len(itemset)):
        for ante in combinations(itemset, r):
            cons = tuple(x for x in itemset if x not in ante)
            conf = cnt / freq[ante]
            lift = conf / (freq[cons] / N)
            if conf >= MIN_CONF and lift >= MIN_LIFT:
                rules.append({
                    "antecedent": " + ".join(names[prod_index[i]] for i in ante),
                    "consequent": " + ".join(names[prod_index[i]] for i in cons),
                    "support": cnt / N, "confidence": conf, "lift": lift, "count": cnt})
rules = pd.DataFrame(rules).sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
rules.round(4).to_csv(os.path.join(OUT, "association_rules.csv"), index=False)
print(f"\n{len(freq)} frequent itemsets -> {len(rules)} rules (conf>={MIN_CONF}, lift>={MIN_LIFT})")
print(rules.head(12).round(3).to_string())

# ------------------------------------------- cross-check with a pandas pair count
pairs = (ok[["invoice_id", "product_id"]].drop_duplicates()
         .merge(ok[["invoice_id", "product_id"]].drop_duplicates(), on="invoice_id"))
pairs = pairs[pairs.product_id_x < pairs.product_id_y]
top_pair = pairs.groupby(["product_id_x", "product_id_y"]).size().sort_values(ascending=False)
(a, b), c_pd = top_pair.index[0], int(top_pair.iloc[0])
ia, ib = list(prod_index).index(a), list(prod_index).index(b)
c_ap = freq.get(tuple(sorted((ia, ib))))
print(f"\nCross-check top pair {names[a]} + {names[b]}: pandas={c_pd}  apriori={c_ap}",
      "OK" if c_pd == c_ap else "MISMATCH")
top_pair_df = top_pair.head(15).reset_index()
top_pair_df.columns = ["product_a", "product_b", "baskets"]
top_pair_df["item_a"] = top_pair_df.product_a.map(names)
top_pair_df["item_b"] = top_pair_df.product_b.map(names)
top_pair_df[["item_a", "item_b", "baskets"]].to_csv(os.path.join(OUT, "top_product_pairs.csv"), index=False)

# ------------- validation on the synthetic data: how many planted bundles are found?
sys.path.insert(0, os.path.join(ROOT, "data"))
from generate_data import BUNDLES
found_pairs = {frozenset((names[prod_index[i]], names[prod_index[j]]))
               for it in freq if len(it) == 2 for i, j in [it]}
rule_pairs = {frozenset((r.antecedent, r.consequent)) for r in rules.itertuples()
              if "+" not in r.antecedent and "+" not in r.consequent}
rec = []
for bndl in BUNDLES:
    pairs_in = [frozenset(p) for p in combinations(bndl, 2)]
    rec.append(any(p in rule_pairs for p in pairs_in))
print(f"Planted bundles recovered as rules: {sum(rec)} / {len(BUNDLES)}")

write_json({"baskets": N, "items": M.shape[1], "min_support": MIN_SUPPORT, "min_confidence": MIN_CONF,
            "min_lift": MIN_LIFT, "frequent_itemsets": {str(l): sum(1 for i in freq if len(i) == l) for l in range(1, MAX_LEN + 1)},
            "rules": len(rules), "planted_bundles_recovered": f"{sum(rec)}/{len(BUNDLES)}",
            "crosscheck_top_pair_match": bool(c_pd == c_ap)}, "basket_results.json")

# ------------------------------------------------------------------ figures
top = rules[(~rules.antecedent.str.contains(r"\+")) & (~rules.consequent.str.contains(r"\+"))].head(10)
lab = (top.antecedent + "  ->  " + top.consequent)[::-1]
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.barh(lab, top.lift[::-1], color=BLUE)
for y_, (l_, c_) in enumerate(zip(top.lift[::-1], top.confidence[::-1])):
    ax.text(l_ + .15, y_, f"conf {c_:.0%}", va="center", fontsize=8, color=GREY)
ax.set_xlabel("Lift"); ax.set_title("Top single-item association rules by lift")
ax.grid(axis="y", visible=False); ax.set_xlim(0, top.lift.max() * 1.2)
savefig("fig15_top_rules_lift.png")

fig, ax = plt.subplots(figsize=(6.2, 4.4))
sc = ax.scatter(rules.support * 100, rules.confidence * 100, c=rules.lift, cmap="viridis", s=34, alpha=.85)
plt.colorbar(sc, label="Lift")
ax.set_xlabel("Support (% of baskets)"); ax.set_ylabel("Confidence (%)")
ax.set_title("Association rules: support vs confidence")
savefig("fig16_rules_scatter.png")
