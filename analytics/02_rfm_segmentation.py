#!/usr/bin/env python3
"""Step 2 - Customer segmentation with RFM features + K-Means clustering."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from common import *

tx = load_transactions(with_products=False)
ok = tx[tx.is_returned == 0]

rfm = ok.groupby("customer_id").agg(
    last_purchase=("invoice_date", "max"),
    frequency=("invoice_id", "nunique"),
    monetary=("net_amount", "sum")).reset_index()
rfm["recency"] = (REF_DATE - rfm.last_purchase).dt.days
rfm = rfm[["customer_id", "recency", "frequency", "monetary"]]

# Quintile RFM scores (5 = best) - same logic as NTILE(5) in Hive query Q9
rfm["r_score"] = pd.qcut(rfm.recency.rank(method="first", ascending=False), 5, labels=False) + 1
rfm["f_score"] = pd.qcut(rfm.frequency.rank(method="first"), 5, labels=False) + 1
rfm["m_score"] = pd.qcut(rfm.monetary.rank(method="first"), 5, labels=False) + 1

# Features for clustering: log-scale the right-skewed variables, then standardise
X = np.column_stack([np.log1p(rfm.recency), np.log1p(rfm.frequency), np.log1p(rfm.monetary)])
Xs = StandardScaler().fit_transform(X)

# ---- choose k --------------------------------------------------------------
ks = list(range(2, 9))
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(Xs, km.labels_, sample_size=3000, random_state=RANDOM_STATE))
print("k   inertia   silhouette")
for k, i, s in zip(ks, inertia, sil):
    print(f"{k}   {i:9.0f}   {s:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].plot(ks, inertia, "o-", color=BLUE); axes[0].set_title("Elbow method")
axes[0].set_xlabel("k (clusters)"); axes[0].set_ylabel("Inertia (WCSS)")
axes[1].plot(ks, sil, "o-", color=ORANGE); axes[1].set_title("Silhouette score")
axes[1].set_xlabel("k (clusters)"); axes[1].set_ylabel("Silhouette")
plt.tight_layout(); savefig("fig06_kmeans_k_selection.png")

# Choose the best silhouette among 3..6 clusters (a business-usable range)
cand = {k: s for k, s in zip(ks, sil) if 3 <= k <= 6}
K = max(cand, key=cand.get)
km = KMeans(n_clusters=K, n_init=20, random_state=RANDOM_STATE).fit(Xs)
rfm["cluster"] = km.labels_
print(f"\nChosen k = {K}  (silhouette {cand[K]:.3f})")

prof = rfm.groupby("cluster").agg(customers=("customer_id", "size"),
                                  recency=("recency", "mean"), frequency=("frequency", "mean"),
                                  monetary=("monetary", "mean"), total_revenue=("monetary", "sum")).reset_index()
prof["revenue_share_pct"] = 100 * prof.total_revenue / prof.total_revenue.sum()
prof["customer_share_pct"] = 100 * prof.customers / prof.customers.sum()
print(prof.round(1).to_string(index=False))

# ---- business names from the centroids -------------------------------------
z = lambda s: (s - s.mean()) / s.std(ddof=0)
prof["value_index"] = z(np.log(prof.frequency)) + z(np.log(prof.monetary)) - z(np.log(prof.recency))
prof = prof.sort_values("value_index", ascending=False).reset_index(drop=True)
names = {}
recent_rank = 0                      # rank among customers who bought recently
for i, row in prof.iterrows():
    if row.recency > 120:            # no purchase for 4+ months
        nm = "At-risk (was active)" if row.frequency >= 8 else "Lost / dormant"
    else:
        nm = ["Champions", "Loyal regulars"][recent_rank] if recent_rank < 2 else "Occasional buyers"
        recent_rank += 1
    names[int(row.cluster)] = nm
# make sure names are unique
seen = {}
for c, nm in list(names.items()):
    seen[nm] = seen.get(nm, 0) + 1
    if seen[nm] > 1:
        names[c] = f"{nm} ({seen[nm]})"
prof["segment"] = prof.cluster.map(names)
rfm["segment"] = rfm.cluster.map(names)
print("\n", prof[["segment", "customers", "recency", "frequency", "monetary", "revenue_share_pct"]].round(1).to_string(index=False))

rfm.round(2).to_csv(os.path.join(OUT, "rfm_segments.csv"), index=False)
prof.round(2).to_csv(os.path.join(OUT, "rfm_segment_profile.csv"), index=False)
write_json({"k": K, "silhouette": cand[K], "k_scan": {str(k): {"inertia": i, "silhouette": s}
           for k, i, s in zip(ks, inertia, sil)}}, "rfm_model.json")

# ---- figures ---------------------------------------------------------------
order = list(prof.segment)
seg_color = {s: PALETTE[i] for i, s in enumerate(order)}
pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xs)
P2 = pca.transform(Xs)
fig, ax = plt.subplots(figsize=(6.5, 4.6))
for s in order:
    m = (rfm.segment == s).values
    ax.scatter(P2[m, 0], P2[m, 1], s=7, alpha=.55, color=seg_color[s], label=s)
ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.0f}% variance)")
ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.0f}% variance)")
ax.set_title("Customer segments (PCA projection of RFM)")
ax.legend(markerscale=3, loc="best")
savefig("fig07_rfm_clusters_pca.png")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].bar(order, prof.customer_share_pct, color=[seg_color[s] for s in order])
axes[0].set_title("Share of customers (%)")
axes[1].bar(order, prof.revenue_share_pct, color=[seg_color[s] for s in order])
axes[1].set_title("Share of revenue (%)")
for a in axes:
    a.tick_params(axis="x", rotation=25); a.grid(axis="x", visible=False)
    for lbl in a.get_xticklabels():
        lbl.set_ha("right")
plt.tight_layout(); savefig("fig08_segment_value.png")
