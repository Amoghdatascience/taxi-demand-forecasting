"""One global LightGBM model for all 73 zones, plus calibrated prediction intervals.

Point forecast: a single model trained on every zone at once, with zone as a
categorical feature. Objective, target transform and weather are chosen on a
time-ordered validation month (May), never on the test month (June).

Intervals: LightGBM quantile models (10th and 90th percentile) give a raw 80%
band; conformalized quantile regression (CQR) then widens or narrows it on
held-out data so the coverage is what it claims. Scores are normalised by the
band width, so busy and quiet zones get proportionally sized adjustments.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np

BASE_PARAMS = dict(
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=50,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
    seed=7,
    deterministic=True,
    force_row_wise=True,
)

# Candidate point models compared on the validation month.
CANDIDATES = {
    "l1_raw":      dict(objective="l1", log_target=False),
    "l2_log":      dict(objective="regression", log_target=True),
    "poisson":     dict(objective="poisson", log_target=False),
    "tweedie":     dict(objective="tweedie", log_target=False),
}


@dataclass
class PointModel:
    objective: str
    log_target: bool
    use_weather: bool
    num_boost_round: int
    booster: lgb.Booster | None = None
    feature_names: list = field(default_factory=list)

    def _cols(self, X):
        return [c for c in X.columns if self.use_weather or not c.startswith("w_")]

    def fit(self, X, y):
        self.feature_names = self._cols(X)
        target = np.log1p(y) if self.log_target else y
        data = lgb.Dataset(X[self.feature_names], target, categorical_feature=["zone"])
        params = dict(BASE_PARAMS, objective=self.objective)
        self.booster = lgb.train(params, data, num_boost_round=self.num_boost_round)
        return self

    def predict(self, X):
        raw = self.booster.predict(X[self.feature_names])
        pred = np.expm1(raw) if self.log_target else raw
        return np.clip(pred, 0, None)


def select_point_model(X_tr, y_tr, X_va, y_va, max_rounds=4000, log=print):
    """Train each candidate with early stopping on validation MAE; return results sorted best-first."""
    results = []
    for use_weather in (False, True):
        cols = [c for c in X_tr.columns if use_weather or not c.startswith("w_")]
        for name, spec in CANDIDATES.items():
            t_tr = np.log1p(y_tr) if spec["log_target"] else y_tr
            t_va = np.log1p(y_va) if spec["log_target"] else y_va
            dtrain = lgb.Dataset(X_tr[cols], t_tr, categorical_feature=["zone"])
            dvalid = lgb.Dataset(X_va[cols], t_va, categorical_feature=["zone"], reference=dtrain)

            def mae_on_counts(preds, data, log_target=spec["log_target"]):
                truth = data.get_label()
                if log_target:
                    preds, truth = np.expm1(preds), np.expm1(truth)
                return "count_mae", float(np.mean(np.abs(np.clip(preds, 0, None) - truth))), False

            booster = lgb.train(
                dict(BASE_PARAMS, objective=spec["objective"], metric="None"),
                dtrain, num_boost_round=max_rounds, valid_sets=[dvalid],
                feval=mae_on_counts,
                callbacks=[lgb.early_stopping(200, verbose=False)],
            )
            mae = booster.best_score["valid_0"]["count_mae"]
            results.append(dict(candidate=name, objective=spec["objective"],
                                log_target=spec["log_target"], use_weather=use_weather,
                                best_iteration=booster.best_iteration, val_mae=mae))
            log(f"  {name:<8} weather={str(use_weather):<5} rounds={booster.best_iteration:>4}  val MAE={mae:.3f}")
    return sorted(results, key=lambda r: r["val_mae"])


@dataclass
class IntervalModel:
    """80% prediction interval: quantile LightGBM + normalised CQR calibration."""
    alpha: float = 0.2
    num_boost_round: int = 1500
    use_weather: bool = False
    lo: lgb.Booster | None = None
    hi: lgb.Booster | None = None
    q_hat: float = 0.0
    feature_names: list = field(default_factory=list)

    def fit(self, X, y):
        self.feature_names = [c for c in X.columns if self.use_weather or not c.startswith("w_")]
        data = lgb.Dataset(X[self.feature_names], y, categorical_feature=["zone"])
        common = dict(BASE_PARAMS, objective="quantile")
        self.lo = lgb.train(dict(common, alpha=self.alpha / 2), data, self.num_boost_round)
        self.hi = lgb.train(dict(common, alpha=1 - self.alpha / 2), data, self.num_boost_round)
        return self

    def raw_interval(self, X):
        lo = self.lo.predict(X[self.feature_names])
        hi = self.hi.predict(X[self.feature_names])
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return np.clip(lo, 0, None), np.clip(hi, 0, None)

    def calibrate(self, X_cal, y_cal):
        """Normalised CQR: score = how far outside the band, in units of band width (+1)."""
        lo, hi = self.raw_interval(X_cal)
        scale = hi - lo + 1.0
        scores = np.maximum((lo - y_cal) / scale, (y_cal - hi) / scale)
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        return self

    def interval(self, X):
        lo, hi = self.raw_interval(X)
        scale = hi - lo + 1.0
        return np.clip(lo - self.q_hat * scale, 0, None), hi + self.q_hat * scale
