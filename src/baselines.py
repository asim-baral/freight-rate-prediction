"""The simple reference the other models have to beat."""

import numpy as np
import pandas as pd

from .data import TARGET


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
