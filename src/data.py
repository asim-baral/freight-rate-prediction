"""Loading, cleaning and input features. Nothing in this module uses the target."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGET = "posted_rate"


def load_train() -> pd.DataFrame:
    return pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])


def load_validation() -> pd.DataFrame:
    return pd.read_csv(DATA / "validation.csv", parse_dates=["date"])


def daily_market_index(df: pd.DataFrame) -> pd.Series:
    """Mean market_index per calendar day. It is an input, not a label."""
    return df.groupby("date")["market_index"].mean()


def clean(df: pd.DataFrame, daily_index: pd.Series) -> pd.DataFrame:
    """Repair known input problems.

    - Negative weights are sign errors: their rates match the same positive weight.
    - A missing market_index takes the mean of the same day.
    - A missing weight stays missing. Filling it needs a statistic learned from the
      training rows, so that belongs to the model.
    """
    out = df.copy()
    out["weight"] = out["weight"].abs()
    day_mean = out["date"].map(daily_index)
    if "market_index" in out:
        out["market_index"] = out["market_index"].fillna(day_mean)
    else:  # the December chart rows have no market_index column
        out["market_index"] = day_mean
    if out["market_index"].isna().any():
        raise ValueError("market_index is unavailable for at least one day")
    return out


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city. Every city has constant coordinates in the data."""
    parts = []
    for frame in frames:
        for end in ("pickup", "delivery"):
            part = frame[[end, f"{end}_lat", f"{end}_lon"]]
            parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).groupby("city")[["lat", "lon"]].first()


def quarter_end_ramp(dates: pd.Series) -> np.ndarray:
    """0 outside Mar/Jun/Sep/Dec; climbs to 1 on the last day of those months."""
    progress = dates.dt.day / dates.dt.days_in_month
    return np.where(dates.dt.month % 3 == 0, progress, 0.0)
