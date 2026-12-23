"""Feature builder shared by training and forecasting.

One function, build_features(history, target_idx, ...), computes every
feature from rows strictly before each target hour. Training calls it on the
full Jan-May matrix; forecasting calls it on a test entry's 30-day window with
target_idx = [720] (the hour right after the window). Identical code on both
paths means no train/serve skew.

All features for target hour t only read history[t - lag] with lag >= 1, so
nothing from hour t or later can leak in.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from forecast.data import N_ZONES

HOURLY_LAGS = list(range(1, 25))                      # the last 24 hours
DAILY_LAGS = [24 * d for d in (2, 3, 4, 5, 6, 7, 14, 21, 28)]  # same hour, earlier days
EXTRA_LAGS = [25, 47, 167, 169]                       # around yesterday / last week
ALL_LAGS = sorted(set(HOURLY_LAGS + DAILY_LAGS + EXTRA_LAGS))

# 2017 US federal holidays inside the data range (Jan-Jun).
HOLIDAYS = {pd.Timestamp(d).date() for d in
            ("2017-01-01", "2017-01-02", "2017-01-16", "2017-02-20", "2017-05-29")}

CATEGORICAL = ["zone"]


def _lag(history: np.ndarray, target_idx: np.ndarray, lag: int) -> np.ndarray:
    """history[t - lag] for every target t, NaN where that is before the start."""
    src = target_idx - lag
    out = np.full((len(target_idx), history.shape[1]), np.nan)
    ok = src >= 0
    out[ok] = history[src[ok]]
    return out


def _window_stats(csum, csum_sq, target_idx, width):
    """Mean and std of the `width` hours before each target (NaN if not enough history)."""
    start = target_idx - width
    ok = start >= 0
    mean = np.full((len(target_idx), csum.shape[1]), np.nan)
    std = np.full_like(mean, np.nan)
    s = csum[target_idx[ok]] - csum[start[ok]]
    sq = csum_sq[target_idx[ok]] - csum_sq[start[ok]]
    mean[ok] = s / width
    std[ok] = np.sqrt(np.maximum(sq / width - mean[ok] ** 2, 0))
    return mean, std


def build_features(history: np.ndarray, target_idx, target_times, weather: pd.DataFrame | None = None):
    """
    Long-format features: one row per (target hour, zone), in that order.

    history      (n_hours, 73) demand; only rows before each target are read
    target_idx   positions in `history` being forecast (may equal len(history))
    target_times timestamps of those targets
    weather      optional daily weather (index = date, columns w_*)
    """
    history = np.asarray(history, dtype=float)
    target_idx = np.asarray(target_idx, dtype=int)
    target_times = pd.DatetimeIndex(target_times)
    n_t = len(target_idx)

    cols: dict[str, np.ndarray] = {}
    lags = {lag: _lag(history, target_idx, lag) for lag in ALL_LAGS}
    for lag in ALL_LAGS:
        cols[f"lag_{lag}"] = lags[lag]

    # Same-hour profiles: the daily and weekly cycles the ACF shows.
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN early rows -> NaN
        cols["same_hour_mean_7d"] = np.nanmean(np.stack([lags[24 * d] for d in range(1, 8)]), axis=0)
        cols["same_hour_mean_4w"] = np.nanmean(
            np.stack([lags[168], lags[336], lags[504], lags[672]]), axis=0)

    csum = np.vstack([np.zeros((1, history.shape[1])), np.cumsum(history, axis=0)])
    csum_sq = np.vstack([np.zeros((1, history.shape[1])), np.cumsum(history ** 2, axis=0)])
    for width in (3, 24, 168, 720):
        mean, std = _window_stats(csum, csum_sq, target_idx, width)
        cols[f"roll_mean_{width}"] = mean
        if width in (24, 168):
            cols[f"roll_std_{width}"] = std

    # Momentum: is today running above or below yesterday at this hour?
    cols["diff_1_25"] = lags[1] - lags[25]
    cols["ratio_1_25"] = (lags[1] + 1) / (lags[25] + 1)
    # Yesterday's change from this hour into the next one.
    cols["yday_step"] = lags[23] - lags[24]

    # Flatten (n_t, 73) -> (n_t * 73,), target-major.
    frame = pd.DataFrame({name: arr.reshape(-1) for name, arr in cols.items()})
    frame["zone"] = np.tile(np.arange(N_ZONES), n_t)

    hours = np.repeat(target_times.hour.to_numpy(), N_ZONES)
    dows = np.repeat(target_times.day_of_week.to_numpy(), N_ZONES)
    frame["hour"] = hours
    frame["dow"] = dows
    frame["is_weekend"] = (dows >= 5).astype(int)
    # Peak definition from the original EDA: 16-20 every day, plus 6-10 on weekdays.
    frame["peak_hour"] = (((hours >= 16) & (hours <= 20)) |
                          ((dows < 5) & (hours >= 6) & (hours <= 10))).astype(int)
    dates = target_times.date
    frame["holiday"] = np.repeat(np.array([d in HOLIDAYS for d in dates], dtype=int), N_ZONES)

    if weather is not None:
        w = weather.reindex(dates)
        for col in weather.columns:
            frame[col] = np.repeat(w[col].to_numpy(dtype=float), N_ZONES)

    frame["zone"] = pd.Categorical(frame["zone"], categories=range(N_ZONES))
    return frame


def training_frame(history, weather=None, min_history: int = 168):
    """Features + target for every hour that has at least `min_history` hours before it."""
    target_idx = np.arange(min_history, len(history.times))
    X = build_features(history.demand, target_idx, history.times[target_idx], weather)
    y = history.demand[target_idx].reshape(-1)
    times = np.repeat(history.times[target_idx].to_numpy(), N_ZONES)
    return X, y, times


def test_frame(entries, weather_from_entry: bool = True):
    """Features for each test entry, built from that entry's 30-day window only."""
    from forecast.data import weather_row_to_dict

    frames = []
    for entry in entries:
        window = np.asarray(entry["demand"], dtype=float)
        dt = pd.Timestamp(entry["dt"])
        weather = None
        if weather_from_entry:
            weather = pd.DataFrame([weather_row_to_dict(entry["weather"][-1])], index=[dt.date()])
        frames.append(build_features(window, [len(window)], [dt], weather))
    return pd.concat(frames, ignore_index=True)
