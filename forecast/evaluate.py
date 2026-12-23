"""Metrics, baselines and error analysis for the June test month."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecast.data import N_ZONES

# Seasonal-naive baselines, read straight from the feature frame.
BASELINES = {
    "last_hour": "lag_1",
    "same_hour_yesterday": "lag_24",
    "same_hour_last_week": "lag_168",
    "same_hour_mean_4_weeks": "same_hour_mean_4w",
}


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def results_frame(entries, answers, X_test, point, lo, hi):
    """One row per (test hour, zone) with actual, forecast, interval and baselines."""
    times = pd.to_datetime(np.repeat([e["dt"] for e in entries], N_ZONES))
    df = pd.DataFrame({
        "time": times,
        "zone": np.tile(np.arange(N_ZONES), len(entries)),
        "actual": answers.reshape(-1),
        "forecast": point,
        "forecast_int": np.rint(point),   # task output: non-negative integers
        "lo": lo, "hi": hi,
    })
    for name, col in BASELINES.items():
        df[f"base_{name}"] = X_test[col].to_numpy()
    df["abs_err"] = (df["forecast"] - df["actual"]).abs()
    df["covered"] = (df["actual"] >= df["lo"]) & (df["actual"] <= df["hi"])
    df["hour"] = df["time"].dt.hour
    df["is_weekend"] = df["time"].dt.day_of_week >= 5
    df["date"] = df["time"].dt.date
    return df


def summary_metrics(df, raw_lo, raw_hi):
    out = {
        "test_mae": mae(df.forecast, df.actual),
        "test_mae_integer_output": mae(df.forecast_int, df.actual),
        "test_rmse": float(np.sqrt(np.mean((df.forecast - df.actual) ** 2))),
        "test_wape": float(df.abs_err.sum() / df.actual.sum()),
        "baselines_mae": {n: mae(df[f"base_{n}"], df.actual) for n in BASELINES},
        "interval_80": {
            "raw_coverage": float(np.mean((df.actual >= raw_lo) & (df.actual <= raw_hi))),
            "raw_mean_width": float(np.mean(raw_hi - raw_lo)),
            "calibrated_coverage": float(df.covered.mean()),
            "calibrated_mean_width": float((df.hi - df.lo).mean()),
        },
    }
    zone_err = df.groupby("zone").abs_err.sum().sort_values(ascending=False)
    out["share_of_error_top10_zones"] = float(zone_err.head(10).sum() / zone_err.sum())
    return out


def zone_table(df):
    best_base = min(BASELINES, key=lambda n: mae(df[f"base_{n}"], df.actual))
    g = df.groupby("zone")
    table = pd.DataFrame({
        "mean_actual": g.actual.mean(),
        "mae": g.abs_err.mean(),
        "wape": g.abs_err.sum() / g.actual.sum().replace(0, np.nan),
        f"mae_{best_base}": g.apply(lambda x: mae(x[f"base_{best_base}"], x.actual)),
        "coverage_80": g.covered.mean(),
        "mean_interval_width": (df.hi - df.lo).groupby(df.zone).mean(),
    })
    table["skill_vs_baseline"] = 1 - table["mae"] / table[f"mae_{best_base}"]
    table["share_of_total_error"] = g.abs_err.sum() / df.abs_err.sum()
    return table.sort_values("share_of_total_error", ascending=False).round(4), best_base


def hour_table(df):
    t = df.groupby(["is_weekend", "hour"]).agg(
        mae=("abs_err", "mean"), mean_actual=("actual", "mean"), coverage_80=("covered", "mean"))
    t["base_same_hour_last_week_mae"] = df.groupby(["is_weekend", "hour"]).apply(
        lambda x: mae(x.base_same_hour_last_week, x.actual))
    return t.round(4)


def coverage_by_volume(df):
    zone_mean = df.groupby("zone").actual.mean()
    tiers = pd.qcut(zone_mean, 3, labels=["quiet zones", "medium zones", "busy zones"])
    tier = df.zone.map(tiers)
    return df.groupby(tier, observed=True).agg(
        coverage_80=("covered", "mean"), mae=("abs_err", "mean"),
        mean_actual=("actual", "mean")).round(4)


def worst_errors(df, n=10):
    cols = ["time", "zone", "actual", "forecast", "abs_err", "base_same_hour_last_week"]
    worst = df.nlargest(n, "abs_err")[cols].copy()
    num = worst.select_dtypes("number").columns.drop("zone")
    worst[num] = worst[num].round(1)
    return worst


def daily_mae(df):
    return df.groupby("date").agg(mae=("abs_err", "mean"), actual=("actual", "sum")).round(3)


# ── Figures ───────────────────────────────────────────────────────────────────
STYLE = dict(model="#2563eb", base="#9ca3af", band="#93c5fd", actual="#111827", bad="#dc2626")


def plot_all(df, zones, hours, daily, importance, best_base, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10})

    # 1. MAE by zone, busiest first.
    z = zones.sort_values("mean_actual", ascending=False)
    fig, ax = plt.subplots(figsize=(13, 4))
    x = np.arange(len(z))
    ax.bar(x - 0.2, z[f"mae_{best_base}"], 0.4, color=STYLE["base"], label=f"Baseline ({best_base.replace('_', ' ')})")
    ax.bar(x + 0.2, z["mae"], 0.4, color=STYLE["model"], label="Global LightGBM")
    ax.set_xticks(x, z.index, fontsize=6, rotation=90)
    ax.set_xlabel("Zone (busiest on the left)"); ax.set_ylabel("MAE (trips / hour)")
    ax.set_title("June 2017 test error by zone"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "mae_by_zone.png"); plt.close(fig)

    # 2. MAE by hour, weekday vs weekend.
    fig, ax = plt.subplots(figsize=(9, 4))
    for weekend, ls in ((False, "-"), (True, "--")):
        h = hours.loc[weekend]
        label = "weekend" if weekend else "weekday"
        ax.plot(h.index, h["mae"], ls, color=STYLE["model"], marker="o", ms=3, label=f"Model, {label}")
        ax.plot(h.index, h["base_same_hour_last_week_mae"], ls, color=STYLE["base"], label=f"Same hour last week, {label}")
    ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Hour of day"); ax.set_ylabel("MAE (trips / hour)")
    ax.set_title("Where in the day the model misses"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "mae_by_hour.png"); plt.close(fig)

    # 3. Forecast + calibrated 80% band for the busiest zone, first week of June.
    busiest = zones["mean_actual"].idxmax()
    w = df[(df.zone == busiest) & (df.time < df.time.min() + pd.Timedelta(days=7))]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(w.time, w.lo, w.hi, color=STYLE["band"], alpha=0.5, label="80% interval (calibrated)")
    ax.plot(w.time, w.forecast, color=STYLE["model"], lw=1.5, label="Forecast")
    ax.plot(w.time, w.actual, color=STYLE["actual"], lw=1, label="Actual")
    missed = w[~w.covered]
    ax.scatter(missed.time, missed.actual, color=STYLE["bad"], s=12, zorder=3, label="Outside interval")
    ax.set_ylabel("Trips / hour"); ax.set_title(f"Zone {busiest}: next-hour forecast, 1-7 June 2017")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "interval_busiest_zone.png"); plt.close(fig)

    # 4. Day-by-day MAE.
    fig, ax = plt.subplots(figsize=(10, 3.5))
    dd = pd.to_datetime(daily.index)
    ax.bar(dd, daily["mae"], color=[STYLE["bad"] if d.day_of_week >= 5 else STYLE["model"] for d in dd])
    ax.set_ylabel("MAE"); ax.set_title("Daily test MAE, June 2017 (red = weekend)")
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out / "daily_mae.png"); plt.close(fig)

    # 5. Feature importance (gain).
    top = importance.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.index, top.values, color=STYLE["model"])
    ax.set_xlabel("Share of total gain"); ax.set_title("Top 20 features")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png"); plt.close(fig)
