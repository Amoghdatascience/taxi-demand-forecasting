"""Load the competition data into plain arrays.

Training data: five monthly CSVs of hourly pickups per zone, pivoted into one
(hours x 73) matrix. Test data: the organisers' pickle files, read with the
NumPy-only unpickler in safe_pickle.py.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from forecast.safe_pickle import load_pickle_gz

N_ZONES = 73
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Order of the columns in weather.csv and in each test entry's weather rows.
WEATHER_COLUMNS = ["DATE", "AWND", "PGTM", "PRCP", "SNOW", "SNWD", "TAVG", "TMAX", "TMIN",
                   "TSUN", "WDF2", "WDF5", "WSF2", "WSF5", "WT01", "WT02", "WT03", "WT04",
                   "WT05", "WT06", "WT08"]
# Daily weather fields used as features (the rest are mostly empty).
WEATHER_FEATURES = ["PRCP", "SNOW", "SNWD", "TMAX", "TMIN", "AWND"]


@dataclass
class History:
    """Hourly demand matrix: demand[i, z] = pickups in zone z during times[i]."""
    times: pd.DatetimeIndex
    demand: np.ndarray  # (n_hours, 73), float


def load_history(data_dir: Path = DATA_DIR) -> History:
    files = sorted(glob.glob(str(data_dir / "2017-0*_1H_zone.csv")))
    if not files:
        raise FileNotFoundError(f"No 2017-*_1H_zone.csv files in {data_dir}")
    trips = pd.concat((pd.read_csv(f, usecols=["PUZone", "Count", "PUTime"]) for f in files),
                      ignore_index=True)
    trips["PUTime"] = pd.to_datetime(trips["PUTime"])
    wide = trips.pivot(index="PUTime", columns="PUZone", values="Count").sort_index()

    expected = pd.date_range(wide.index.min(), wide.index.max(), freq="h")
    if len(wide) != len(expected) or wide.shape[1] != N_ZONES or wide.isna().any().any():
        raise ValueError("Training data must have every hour for all 73 zones")
    return History(times=wide.index, demand=wide.to_numpy(dtype=float))


def weather_row_to_dict(row) -> dict:
    """One weather row (list in WEATHER_COLUMNS order) -> {feature: float or nan}."""
    values = dict(zip(WEATHER_COLUMNS, row))
    out = {}
    for name in WEATHER_FEATURES:
        try:
            out[f"w_{name.lower()}"] = float(values[name])
        except (TypeError, ValueError):
            out[f"w_{name.lower()}"] = np.nan
    return out


def load_weather(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Daily weather indexed by date, with w_* feature columns."""
    raw = pd.read_csv(data_dir / "weather.csv").dropna(how="all")
    rows = [weather_row_to_dict(r) for r in raw[WEATHER_COLUMNS].itertuples(index=False)]
    df = pd.DataFrame(rows, index=pd.to_datetime(raw["DATE"], format="%m/%d/%y").dt.date)
    return df


def load_test(data_dir: Path = DATA_DIR):
    """(entries, answers): entries are dicts with dt, demand (720, 73), weather, neighbors."""
    entries = load_pickle_gz(data_dir / "test.pkl.gz")
    answers = np.asarray(load_pickle_gz(data_dir / "test_answer.pkl.gz"), dtype=float)
    if len(entries) != len(answers):
        raise ValueError("test and test_answer have different lengths")
    return entries, answers
