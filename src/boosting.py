"""LightGBM, alone and combined with the linear model, plus the search for its settings."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import TARGET, quarter_end_ramp
from .model import RateModel

# From `python -m src.tune` on the three selection backtests. 8,000 trees scored 0.02 points
# better than 4,000 but took twice as long, and changes no conclusion.
TUNED = dict(num_leaves=15, min_child_samples=40, learning_rate=0.05, n_estimators=4000)
TUNED_COMBINED = dict(num_leaves=15, min_child_samples=200, learning_rate=0.03, n_estimators=200)


class Boosting:
    """LightGBM on log(rate). The L1 loss limits the pull of corrupted rates.

    combined=True first fits the linear model, then LightGBM learns to correct its errors.
    """

    def __init__(self, combined=False, quote_signal=False, city_names=None, **settings):
        self.combined, self.quote_signal = combined, quote_signal
        # City names helped LightGBM alone; the linear part of the combined model already has them.
        self.city_names = (not combined) if city_names is None else city_names
        self.settings = {**(TUNED_COMBINED if combined else TUNED), **settings}

    def _features(self, df):
        x = df[["distance", "weight", "market_index", "pickup_lat", "pickup_lon",
                "delivery_lat", "delivery_lon"]].copy()
        x["equipment"] = df["equipment"].map({"Dry Van": 0, "Reefer": 1, "Flatbed": 2})
        x["weekday"] = df["date"].dt.dayofweek
        x["ramp"] = quarter_end_ramp(df["date"])
        if not self.combined:
            x["day"] = df["date"].dt.dayofyear
        if self.city_names:
            for end in ("pickup", "delivery"):
                x[end] = pd.Categorical(df[end], categories=self.cities)
        if self.quote_signal:
            x["quote_signal"] = df["quote_signal"]
        return x

    def fit(self, df, coords=None):
        self.cities = sorted(set(df["pickup"]) | set(df["delivery"]))
        target = np.log(df[TARGET].to_numpy())
        if self.combined:
            self.linear = RateModel().fit(df, coords)
            target = target - np.log(self.linear.predict(df))
        self.trees = lgb.LGBMRegressor(
            objective="l1", subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0,
            n_jobs=2, verbose=-1, deterministic=True, force_row_wise=True, **self.settings,
        ).fit(self._features(df), target)
        return self

    def predict(self, df):
        rate = np.exp(self.trees.predict(self._features(df)))
        return rate * self.linear.predict(df) if self.combined else rate
