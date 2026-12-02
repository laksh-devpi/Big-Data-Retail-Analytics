#!/usr/bin/env python3
"""
Step 4 - Weekly sales forecasting.

Series  : weekly net revenue (weeks end on Sunday), returns and bulk/B2B lines
          (quantity > 10, ~1.6 % of revenue, not forecastable) excluded.
          The partial first and last weeks are dropped.
Features: trend index, festive-season flag (Oct-Nov), sale-month flag,
          lag-1, lag-2, lag-4 and the 4-week rolling mean.
Models  : naive baselines, Linear Regression, Random Forest, Gradient Boosting.
Test    : last 12 weeks held out. Each model is scored twice
            * one-step-ahead  (uses real lags - the "next week" use case)
            * recursive       (uses its own predictions as lags - the "next 8 weeks" use case)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *

HOLDOUT, HORIZON = 12, 8
SALE_MONTHS = {1, 8, 10, 11, 12}

tx = load_transactions(with_products=False)
ok = tx[(tx.is_returned == 0) & (tx.quantity <= 10)]
weekly = ok.set_index("invoice_date").net_amount.resample("W-SUN").sum()
weekly = weekly.iloc[1:-1]                           # drop partial first & last week
weekly.name = "revenue"
print(f"Weekly series: {len(weekly)} weeks, {weekly.index[0].date()} -> {weekly.index[-1].date()}")
weekly.to_csv(os.path.join(OUT, "weekly_revenue.csv"))


def row(date, t, hist):
    return [t, int(date.month in (10, 11)), int(date.month in SALE_MONTHS),
            hist[-1], hist[-2], hist[-4], np.mean(hist[-4:])]


FEATS = ["t", "festive", "sale_month", "lag1", "lag2", "lag4", "roll4"]


def design(series):
    X, y = [], []
    vals = list(series.values)
    for i in range(4, len(series)):
        X.append(row(series.index[i], i, vals[:i])); y.append(vals[i])
    return pd.DataFrame(X, columns=FEATS), np.array(y)


def recursive(model, train, dates):
    hist = list(train.values)
    out = []
    for d in dates:
        p = float(model.predict(pd.DataFrame([row(d, len(hist), hist)], columns=FEATS))[0])
        out.append(p); hist.append(p)
    return np.array(out)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"MAE": np.mean(np.abs(y - p)), "RMSE": np.sqrt(np.mean((y - p) ** 2)),
            "MAPE_%": 100 * np.mean(np.abs((y - p) / y))}


train, test = weekly.iloc[:-HOLDOUT], weekly.iloc[-HOLDOUT:]
Xtr, ytr = design(train)
Xall, yall = design(weekly)
n_tr_rows = len(Xtr)
# rows of the full design matrix that belong to the test period
Xte_one = Xall.iloc[n_tr_rows:]
yte = test.values

models = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Random Forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=.05, max_depth=2,
                                                   subsample=.8, random_state=RANDOM_STATE),
}
rows, one_step, rec = [], {}, {}
# baselines
naive_one = np.r_[train.values[-1], test.values[:-1]]
ma4_one = np.array([np.mean(np.r_[train.values, test.values][len(train) + i - 4: len(train) + i]) for i in range(HOLDOUT)])
for nm, p in [("Naive (last week)", naive_one), ("4-week moving average", ma4_one)]:
    m = metrics(yte, p)
    rows.append({"model": nm, "one_step_MAPE_%": m["MAPE_%"], "one_step_RMSE": m["RMSE"],
                 "recursive_MAPE_%": np.nan, "recursive_RMSE": np.nan})
    one_step[nm] = p
for nm, mdl in models.items():
    mdl.fit(Xtr, ytr)
    p1 = mdl.predict(Xte_one)
    p2 = recursive(mdl, train, test.index)
    m1, m2 = metrics(yte, p1), metrics(yte, p2)
    rows.append({"model": nm, "one_step_MAPE_%": m1["MAPE_%"], "one_step_RMSE": m1["RMSE"],
                 "recursive_MAPE_%": m2["MAPE_%"], "recursive_RMSE": m2["RMSE"]})
    one_step[nm], rec[nm] = p1, p2
res = pd.DataFrame(rows).set_index("model")
print("\n", res.round(2).to_string())
res.round(3).to_csv(os.path.join(OUT, "forecast_model_comparison.csv"))

ml_names = list(models)
best = res.loc[ml_names, "recursive_MAPE_%"].idxmin()
print(f"\nBest ML model on the 12-week recursive hold-out: {best}")

# ---- refit on all data, forecast next 8 weeks ------------------------------
final = models[best].__class__(**models[best].get_params()) if best != "Linear Regression" else \
    make_pipeline(StandardScaler(), LinearRegression())
final.fit(Xall, yall)
future_dates = pd.date_range(weekly.index[-1] + pd.Timedelta(days=7), periods=HORIZON, freq="W-SUN")
fc = recursive(final, weekly, future_dates)
rmse = res.loc[best, "recursive_RMSE"]
fdf = pd.DataFrame({"week_ending": future_dates, "forecast_revenue": fc,
                    "lower": np.maximum(fc - 1.28 * rmse, 0), "upper": fc + 1.28 * rmse})
fdf.round({"forecast_revenue": 0, "lower": 0, "upper": 0}).to_csv(os.path.join(OUT, "forecast_next_8_weeks.csv"), index=False)
print(fdf.round({"forecast_revenue": 0, "lower": 0, "upper": 0}).to_string(index=False))

write_json({"weeks": len(weekly), "holdout_weeks": HOLDOUT, "horizon_weeks": HORIZON, "best_model": best,
            "comparison": res.round(3).to_dict(orient="index"),
            "forecast_total_next8": float(fc.sum()),
            "last8_actual_total": float(weekly.iloc[-HORIZON:].sum())}, "forecast_results.json")

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(9.5, 4))
ax.plot(weekly.index, weekly / 1e6, color=BLUE, lw=1.8, label="Actual weekly revenue")
ax.axvspan(test.index[0], test.index[-1], color=GREY, alpha=.12, label="12-week hold-out")
ax.plot(test.index, np.asarray(one_step[best]) / 1e6, color=ORANGE, lw=1.8, ls="--", label=f"{best} (one-step)")
ax.plot(test.index, rec[best] / 1e6, color=GREEN, lw=1.8, ls=":", label=f"{best} (recursive)")
ax.set_ylabel("Revenue (Rs million)"); ax.set_title("Weekly revenue and hold-out predictions")
ax.legend(ncol=2, loc="upper left"); savefig("fig13_forecast_holdout.png")

fig, ax = plt.subplots(figsize=(9.5, 4))
ax.plot(weekly.index[-26:], weekly.iloc[-26:] / 1e6, color=BLUE, lw=1.8, label="Actual")
ax.plot(fdf.week_ending, fdf.forecast_revenue / 1e6, color=ORANGE, lw=2, marker="o", label=f"Forecast ({best})")
ax.fill_between(fdf.week_ending, fdf.lower / 1e6, fdf.upper / 1e6, color=ORANGE, alpha=.18,
                label="Approx. 80% band (hold-out RMSE)")
ax.set_ylabel("Revenue (Rs million)"); ax.set_title("Forecast: next 8 weeks")
ax.legend(loc="upper left"); savefig("fig14_forecast_next8.png")
