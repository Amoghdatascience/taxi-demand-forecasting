"""Train, select, calibrate and evaluate the global LightGBM forecaster.

    python -m forecast.run            # full run, writes results/
    python -m forecast.run --quick    # fewer boosting rounds, for a smoke test

Protocol (no test-set tuning):
  1. Model selection: train Jan-Apr, validate on May with early stopping.
  2. Point model: refit the winner on Jan-May, predict June once.
  3. Intervals: quantile models trained on Jan-Apr, conformally calibrated
     on May, applied to June.
  4. Error analysis on June: by zone, hour, day, volume tier; worst misses.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import evaluate as ev
from forecast.data import load_history, load_test, load_weather
from forecast.features import test_frame, training_frame
from forecast.model import IntervalModel, PointModel, select_point_model

REPO = Path(__file__).resolve().parent.parent
# Figures recorded in the original repository, for comparison.
REFERENCE = {
    "original_notebook_mlp_test_mae": 14.882,   # Ensemble Model.ipynb output (runs the MLP)
    "original_readme_ensemble_mae": 14.63,      # README claim, not reproducible from the notebook
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="smoke test with few rounds")
    parser.add_argument("--out", type=Path, default=REPO / "results")
    args = parser.parse_args()
    started = time.time()
    out = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading data and building features")
    history, weather = load_history(), load_weather()
    X, y, times = training_frame(history, weather)
    val_start = np.datetime64("2017-05-01")
    tr, va = times < val_start, times >= val_start
    entries, answers = load_test()
    X_test = test_frame(entries)
    print(f"      train rows {tr.sum():,} (Jan-Apr) | validation rows {va.sum():,} (May) | "
          f"test rows {len(X_test):,} (June, {len(entries)} hourly snapshots)")

    print("[2/5] Model selection on May (time-ordered, early stopping)")
    max_rounds = 300 if args.quick else 4000
    ranking = select_point_model(X[tr], y[tr], X[va], y[va], max_rounds=max_rounds)
    pd.DataFrame(ranking).to_csv(out / "model_selection.csv", index=False)
    best = ranking[0]
    print(f"      winner: {best['candidate']} weather={best['use_weather']} "
          f"(val MAE {best['val_mae']:.3f}, {best['best_iteration']} rounds)")

    print("[3/5] Refit on Jan-May, forecast June")
    # A month more data: scale the early-stopped round count by the data ratio.
    rounds = max(50, int(round(best["best_iteration"] * len(y) / tr.sum())))
    point_model = PointModel(best["objective"], best["log_target"], best["use_weather"], rounds).fit(X, y)
    point = point_model.predict(X_test)

    print("[4/5] Prediction intervals: quantile models (Jan-Apr) + conformal calibration (May)")
    iv = IntervalModel(num_boost_round=200 if args.quick else 1500,
                       use_weather=best["use_weather"]).fit(X[tr], y[tr])
    iv.calibrate(X[va], y[va])
    raw_lo, raw_hi = iv.raw_interval(X_test)
    lo, hi = iv.interval(X_test)

    print("[5/5] Error analysis")
    df = ev.results_frame(entries, answers, X_test, point, lo, hi)
    metrics = ev.summary_metrics(df, raw_lo, raw_hi)
    zones, best_base = ev.zone_table(df)
    hours = ev.hour_table(df)
    tiers = ev.coverage_by_volume(df)
    daily = ev.daily_mae(df)
    worst = ev.worst_errors(df)
    gain = pd.Series(point_model.booster.feature_importance("gain"),
                     index=point_model.feature_names).sort_values(ascending=False)
    importance = gain / gain.sum()

    metrics.update({
        "reference": REFERENCE,
        "improvement_vs_original_notebook": 1 - metrics["test_mae"] / REFERENCE["original_notebook_mlp_test_mae"],
        "improvement_vs_readme_claim": 1 - metrics["test_mae"] / REFERENCE["original_readme_ensemble_mae"],
        "best_baseline": best_base,
        "selected_model": {**best, "final_rounds": rounds},
        "conformal_q_hat": iv.q_hat,
        "coverage_by_volume": tiers["coverage_80"].to_dict(),
        "quick_run": args.quick,
        "runtime_seconds": round(time.time() - started, 1),
    })
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    zones.to_csv(out / "error_by_zone.csv")
    hours.to_csv(out / "error_by_hour.csv")
    tiers.to_csv(out / "coverage_by_volume.csv")
    daily.to_csv(out / "error_by_day.csv")
    worst.to_csv(out / "worst_errors.csv", index=False)
    importance.round(5).to_csv(out / "feature_importance.csv", header=["gain_share"])
    ev.plot_all(df, zones, hours, daily, importance, best_base, out / "figures")

    b = metrics["baselines_mae"]
    i80 = metrics["interval_80"]
    print(f"""
Test MAE (June 2017)      {metrics['test_mae']:.3f}   (integer output {metrics['test_mae_integer_output']:.3f})
Original notebook (MLP)   {REFERENCE['original_notebook_mlp_test_mae']:.3f}   -> {metrics['improvement_vs_original_notebook']:+.1%} better
README ensemble claim     {REFERENCE['original_readme_ensemble_mae']:.3f}   -> {metrics['improvement_vs_readme_claim']:+.1%} better
Baselines                 last hour {b['last_hour']:.2f} | yesterday {b['same_hour_yesterday']:.2f} | last week {b['same_hour_last_week']:.2f} | 4-week mean {b['same_hour_mean_4_weeks']:.2f}
80% interval              raw coverage {i80['raw_coverage']:.1%} -> calibrated {i80['calibrated_coverage']:.1%} (mean width {i80['calibrated_mean_width']:.1f} trips)
Top 10 zones              {metrics['share_of_error_top10_zones']:.0%} of all absolute error
Results in {out}  ({metrics['runtime_seconds']}s)""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
