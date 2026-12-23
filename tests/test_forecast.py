"""Guarantees the forecaster depends on. Run: python -m pytest -q"""
import gzip
import pickle

import numpy as np
import pandas as pd
import pytest

from forecast.data import N_ZONES, load_history, load_test, load_weather
from forecast.features import build_features
from forecast.model import IntervalModel
from forecast.safe_pickle import load_pickle_gz


@pytest.fixture(scope="module")
def history():
    return load_history()


def numeric(frame):
    return frame.select_dtypes("number").to_numpy()


def test_history_is_complete(history):
    assert history.demand.shape == (3624, N_ZONES)
    assert not np.isnan(history.demand).any()


@pytest.mark.parametrize("t", [800, 2000, 3623])
def test_train_and_forecast_paths_build_identical_features(history, t):
    """Full-matrix features (training) == 720-hour-window features (forecasting)."""
    w = load_weather()
    full = build_features(history.demand, [t], history.times[[t]], w)
    window = build_features(history.demand[t - 720:t], [720], history.times[[t]], w)
    assert np.allclose(numeric(full), numeric(window), equal_nan=True)


def test_features_never_read_the_target_hour_or_later(history):
    t = 2500
    poisoned = history.demand.copy()
    poisoned[t:] = -1e9
    clean = build_features(history.demand, [t], history.times[[t]])
    dirty = build_features(poisoned, [t], history.times[[t]])
    assert np.allclose(numeric(clean), numeric(dirty), equal_nan=True)


def test_test_windows_roll_forward_one_hour():
    entries, answers = load_test()
    assert len(entries) == len(answers) == 720
    for i in range(0, 719, 97):
        assert np.array_equal(np.asarray(entries[i + 1]["demand"])[-1], answers[i])


class _Exploit:
    def __reduce__(self):
        import os
        return (os.system, ("echo pwned",))


def test_safe_pickle_refuses_non_numpy_globals(tmp_path):
    bad = tmp_path / "bad.pkl.gz"
    with gzip.open(bad, "wb") as fh:
        pickle.dump([_Exploit()], fh)
    with pytest.raises(pickle.UnpicklingError):
        load_pickle_gz(bad)


def test_safe_pickle_loads_numpy(tmp_path):
    ok = tmp_path / "ok.pkl.gz"
    arr = np.arange(12).reshape(3, 4)
    with gzip.open(ok, "wb") as fh:
        pickle.dump([{"demand": arr}], fh)
    assert np.array_equal(load_pickle_gz(ok)[0]["demand"], arr)


def test_conformal_calibration_hits_target_coverage():
    """On synthetic heteroscedastic data, calibrated 80% intervals cover ~80%."""
    rng = np.random.default_rng(0)
    n = 6000
    x = rng.uniform(0, 10, n)
    y = rng.poisson(5 + 20 * x)
    X = pd.DataFrame({"x": x, "zone": pd.Categorical(rng.integers(0, 3, n), categories=range(3))})
    iv = IntervalModel(num_boost_round=60).fit(X[:3000], y[:3000]).calibrate(X[3000:4500], y[3000:4500])
    lo, hi = iv.interval(X[4500:])
    coverage = np.mean((y[4500:] >= lo) & (y[4500:] <= hi))
    assert 0.75 <= coverage <= 0.86, coverage
