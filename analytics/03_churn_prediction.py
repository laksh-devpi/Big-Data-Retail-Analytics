#!/usr/bin/env python3
"""
Step 3 - Customer churn prediction.

Time-based set-up (no information leakage):
    observation window : everything up to CUTOFF  (2026-08-31)  -> features
    prediction window  : CUTOFF+1 .. LABEL_END    (91 days)      -> label
    active base        : customers with >= 1 invoice in the 180 days before CUTOFF
    churned = 1        : active customer who places NO invoice in the prediction window
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *

tx = load_transactions(with_products=False)
cust = load_customers()

hist = tx[tx.invoice_date <= CUTOFF]
future = tx[(tx.invoice_date > CUTOFF) & (tx.invoice_date <= LABEL_END)]

# ---------------------------------------------------------------- active base
last_inv = hist.groupby("customer_id").invoice_date.max()
base_ids = last_inv[last_inv > CUTOFF - pd.Timedelta(days=180)].index

h = hist[hist.customer_id.isin(base_ids)]
ok = h[h.is_returned == 0]
inv_dates = h.drop_duplicates("invoice_id")[["customer_id", "invoice_id", "invoice_date", "channel", "rating"]]

f = pd.DataFrame(index=base_ids)
f["recency_days"] = (CUTOFF - last_inv.loc[base_ids]).dt.days
f["frequency"] = inv_dates.groupby("customer_id").invoice_id.nunique()
f["monetary"] = ok.groupby("customer_id").net_amount.sum()
f["avg_order_value"] = f.monetary / f.frequency
f["avg_items_per_invoice"] = h.groupby("customer_id").size() / f.frequency
f["avg_discount"] = h.groupby("customer_id").discount_pct.mean()
f["return_rate"] = h.groupby("customer_id").is_returned.mean()
f["n_products"] = h.groupby("customer_id").product_id.nunique()
f["non_store_share"] = inv_dates.assign(ns=(inv_dates.channel != "Store")).groupby("customer_id").ns.mean()

r = inv_dates.dropna(subset=["rating"]).groupby("customer_id").rating
f["avg_rating"] = r.mean()
f["rating_share"] = r.size() / f.frequency
f["low_rating_share"] = inv_dates.assign(low=(inv_dates.rating <= 2)).groupby("customer_id").low.mean()

# recent behaviour vs earlier behaviour
last90 = inv_dates[inv_dates.invoice_date > CUTOFF - pd.Timedelta(days=90)]
prev90 = inv_dates[(inv_dates.invoice_date <= CUTOFF - pd.Timedelta(days=90)) &
                   (inv_dates.invoice_date > CUTOFF - pd.Timedelta(days=180))]
f["orders_last_90d"] = last90.groupby("customer_id").invoice_id.nunique()
f["orders_prev_90d"] = prev90.groupby("customer_id").invoice_id.nunique()
f[["orders_last_90d", "orders_prev_90d"]] = f[["orders_last_90d", "orders_prev_90d"]].fillna(0)
f["order_trend"] = (f.orders_last_90d + 1) / (f.orders_prev_90d + 1)
f["spend_last_90d"] = ok[ok.invoice_date > CUTOFF - pd.Timedelta(days=90)].groupby("customer_id").net_amount.sum()
f["spend_last_90d"] = f.spend_last_90d.fillna(0)

# average gap between consecutive invoice dates
d = inv_dates.drop_duplicates(["customer_id", "invoice_date"]).sort_values(["customer_id", "invoice_date"])
d["gap"] = d.groupby("customer_id").invoice_date.diff().dt.days
f["avg_gap_days"] = d.groupby("customer_id").gap.mean()
f["days_since_last_vs_gap"] = f.recency_days / f.avg_gap_days.replace(0, np.nan)

# demographics
c = cust.set_index("customer_id").loc[base_ids]
f["age"] = c.age
f["loyalty_member"] = c.loyalty_member
f["tenure_days"] = (CUTOFF - c.signup_date).dt.days.clip(lower=0)
f = f.join(pd.get_dummies(c[["gender", "region", "preferred_channel"]], drop_first=True).astype(int))

# fill the few structural missing values
f["avg_rating"] = f.avg_rating.fillna(f.avg_rating.mean())
f["avg_gap_days"] = f.avg_gap_days.fillna(f.tenure_days.clip(lower=1))
f["days_since_last_vs_gap"] = f.days_since_last_vs_gap.fillna(f.recency_days)
f["low_rating_share"] = f.low_rating_share.fillna(0)
f["rating_share"] = f.rating_share.fillna(0)            # never rated -> 0
f["monetary"] = f.monetary.fillna(0)
f["avg_order_value"] = f.avg_order_value.fillna(0)

assert not f.isna().any().any(), f.isna().sum()[f.isna().sum() > 0]

# label
buyers_next = set(future.customer_id)
f["churned"] = (~f.index.isin(buyers_next)).astype(int)
f.index.name = "customer_id"
f.round(4).to_csv(os.path.join(OUT, "churn_dataset.csv"))

print(f"Active base: {len(f):,} customers | churned: {f.churned.sum():,} ({100 * f.churned.mean():.1f}%)")

X, y = f.drop(columns="churned"), f.churned
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=RANDOM_STATE)
print(f"Train {len(Xtr):,} / Test {len(Xte):,}")

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=2000, class_weight="balanced", C=.5)),
    "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=4, max_features="sqrt",
                                            class_weight="balanced_subsample", n_jobs=-1,
                                            random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=250, learning_rate=.05, max_depth=3,
                                                    subsample=.8, random_state=RANDOM_STATE),
}
cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
rows, probs = [], {}
for name, mdl in models.items():
    cv_auc = cross_val_score(mdl, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=-1)
    if name == "Gradient Boosting":                       # no class_weight option -> sample weights
        sw = np.where(ytr == 1, (ytr == 0).sum() / (ytr == 1).sum(), 1.0)
        mdl.fit(Xtr, ytr, sample_weight=sw)
    else:
        mdl.fit(Xtr, ytr)
    p = mdl.predict_proba(Xte)[:, 1]
    pred = (p >= .5).astype(int)
    probs[name] = p
    order = np.argsort(-p)
    top10 = order[: max(1, int(.1 * len(p)))]
    rows.append({
        "model": name, "cv_auc_mean": cv_auc.mean(), "cv_auc_std": cv_auc.std(),
        "accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred, zero_division=0),
        "recall": recall_score(yte, pred), "f1": f1_score(yte, pred),
        "roc_auc": roc_auc_score(yte, p), "pr_auc": average_precision_score(yte, p),
        "top10pct_churners_captured": yte.values[top10].sum() / yte.sum(),
        "top10pct_lift": yte.values[top10].mean() / yte.mean(),
    })
res = pd.DataFrame(rows).set_index("model")
print("\n", res.round(3).to_string())
res.round(4).to_csv(os.path.join(OUT, "churn_model_comparison.csv"))

best = res.cv_auc_mean.idxmax()          # select on cross-validation, NOT on the test set
print(f"\nSelected model (highest 5-fold CV ROC-AUC on training data): {best}")
bm, bp = models[best], probs[best]
cm = confusion_matrix(yte, (bp >= .5).astype(int))
print("Confusion matrix (rows = actual, cols = predicted):\n", cm)

# ---- permutation importance on held-out data (model-agnostic)
pi = permutation_importance(bm, Xte, yte, scoring="roc_auc", n_repeats=10,
                            random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
imp.round(4).to_csv(os.path.join(OUT, "churn_feature_importance.csv"), header=["auc_drop"])
print("\nTop features (permutation importance, drop in AUC):\n", imp.head(10).round(4))

write_json({
    "active_base": len(f), "churned": int(f.churned.sum()), "churn_rate_pct": 100 * f.churned.mean(),
    "train_rows": len(Xtr), "test_rows": len(Xte), "n_features": X.shape[1],
    "best_model": best, "confusion_matrix": cm.tolist(),
    "models": res.round(4).to_dict(orient="index"),
    "top_features": imp.head(10).round(4).to_dict(),
}, "churn_results.json")

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(5.6, 4.6))
for (name, p), col in zip(probs.items(), [BLUE, ORANGE, GREEN]):
    fpr, tpr, _ = roc_curve(yte, p)
    ax.plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC {roc_auc_score(yte, p):.3f})")
ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves - churn models (test set)"); ax.legend(loc="lower right")
savefig("fig09_churn_roc.png")

fig, ax = plt.subplots(figsize=(4.4, 3.8))
ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, f"{v}", ha="center", va="center", fontsize=14,
            color="white" if v > cm.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Retained", "Churned"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Retained", "Churned"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix - {best}")
ax.grid(False)
savefig("fig10_churn_confusion.png")

top = imp.head(10)[::-1]
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.barh(top.index, top.values, color=BLUE)
ax.set_xlabel("Drop in ROC-AUC when feature is shuffled")
ax.set_title(f"Top churn drivers - {best}"); ax.grid(axis="y", visible=False)
savefig("fig11_churn_feature_importance.png")

# cumulative gains
fig, ax = plt.subplots(figsize=(5.6, 4.2))
for (name, p), col in zip(probs.items(), [BLUE, ORANGE, GREEN]):
    o = np.argsort(-p)
    gain = np.cumsum(yte.values[o]) / yte.sum()
    ax.plot(np.arange(1, len(p) + 1) / len(p) * 100, gain * 100, color=col, lw=2, label=name)
ax.plot([0, 100], [0, 100], "--", color=GREY, lw=1, label="Random targeting")
ax.set_xlabel("% of customers contacted (highest risk first)")
ax.set_ylabel("% of churners reached"); ax.set_title("Cumulative gains chart"); ax.legend()
savefig("fig12_churn_gains.png")
