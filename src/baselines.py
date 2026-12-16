"""Models the final one has to beat. All share fit(df, coords) and predict(df)."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import TARGET, quarter_end_ramp


class RatePerMile:
    """Median rate per mile by equipment and distance band."""

    def _key(self, df):
        return [df["equipment"], pd.Series(np.digitize(df["distance"], self.edges), df.index)]

    def fit(self, df, coords=None):
        self.edges = np.quantile(df["distance"], np.linspace(0, 1, 11)[1:-1])
        self.table = (df[TARGET] / df["distance"]).groupby(self._key(df)).median()
        return self

    def predict(self, df):
        keys = pd.MultiIndex.from_arrays(self._key(df))
        return self.table.reindex(keys).to_numpy() * df["distance"].to_numpy()


class Boosting:
    """LightGBM on log(rate). The L1 loss limits the pull of corrupted rates."""

    def __init__(self, quote_signal=False):
        self.quote_signal = quote_signal

    def _features(self, df):
        x = df[["distance", "weight", "market_index", "pickup_lat", "pickup_lon",
                "delivery_lat", "delivery_lon"]].copy()
        x["equipment"] = df["equipment"].map({"Dry Van": 0, "Reefer": 1, "Flatbed": 2})
        x["day"] = df["date"].dt.dayofyear
        x["ramp"] = quarter_end_ramp(df["date"])
        if self.quote_signal:
            x["quote_signal"] = df["quote_signal"]
        return x

    def fit(self, df, coords=None):
        self.model = lgb.LGBMRegressor(
            objective="l1", n_estimators=900, learning_rate=0.05, num_leaves=63,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=0, n_jobs=2, verbose=-1, deterministic=True, force_row_wise=True,
        ).fit(self._features(df), np.log(df[TARGET]))
        return self

    def predict(self, df):
        return np.exp(self.model.predict(self._features(df)))
