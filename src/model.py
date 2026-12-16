"""The rate model: a robust linear regression on log(posted_rate).

On the log scale every effect is a percentage, and effects simply add up:

    log(rate) = distance curve + equipment + weight curve
              + market index + weekday wave + trend + quarter-end climb
              + pickup city + delivery city + lane

quote_signal is left out on purpose: it has no link to price in November and December.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

from .data import TARGET, quarter_end_ramp

START = pd.Timestamp("2025-01-01")


def miles_between(lat, lon, lats, lons):
    lat, lon, lats, lons = map(np.radians, (lat, lon, lats, lons))
    a = np.sin((lats - lat) / 2) ** 2 + np.cos(lat) * np.cos(lats) * np.sin((lons - lon) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


class RateModel:
    """fit(df, coords) and predict(df) on cleaned loads.

    `without` removes parts of the model by name. It exists for the ablation study.
    """

    PARTS = ("market index", "weekday wave", "trend", "quarter-end climb",
             "climb by equipment", "lanes", "outlier removal")

    def __init__(self, without=(), city_penalty=2.0, lane_penalty=2.0, neighbours=4, cutoff=4.0):
        unknown = set(without) - set(self.PARTS)
        if unknown:
            raise ValueError(f"unknown parts: {unknown}")
        self.without = set(without)
        self.city_penalty = city_penalty    # higher = city effects pulled closer to zero
        self.lane_penalty = lane_penalty    # a lane with this many loads keeps half its offset
        self.neighbours = neighbours        # known cities used to price a new city
        self.cutoff = cutoff                # loads further off than this many SDs are ignored

    # ---- features -------------------------------------------------------------------------

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        log_miles = np.log(df["distance"].to_numpy())
        weight = df["weight"].fillna(self.typical_weight_).to_numpy()
        reefer = df["equipment"].eq("Reefer").to_numpy(float)
        flatbed = df["equipment"].eq("Flatbed").to_numpy(float)
        centred_miles = log_miles - np.log(1000)

        x = {"base": np.ones(len(df)), "reefer": reefer, "flatbed": flatbed,
             "reefer x miles": reefer * centred_miles, "flatbed x miles": flatbed * centred_miles}
        for name, curve, values in (("miles", self.miles_curve_, log_miles),
                                    ("weight", self.weight_curve_, weight)):
            for i, column in enumerate(curve.transform(values[:, None]).T):
                x[f"{name} curve {i}"] = column

        if "market index" not in self.without:
            x["market index"] = df["market_index"].to_numpy() - 1
        if "weekday wave" not in self.without:
            angle = 2 * np.pi * df["date"].dt.dayofweek.to_numpy() / 7
            x["weekday sin"], x["weekday cos"] = np.sin(angle), np.cos(angle)
        if "trend" not in self.without:
            x["trend per year"] = (df["date"] - START).dt.days.to_numpy() / 365
        if "quarter-end climb" not in self.without:
            climb = quarter_end_ramp(df["date"])
            x["climb"] = climb
            if "climb by equipment" not in self.without:
                x["climb x reefer"], x["climb x flatbed"] = climb * reefer, climb * flatbed
        return pd.DataFrame(x, index=df.index)

    def _city_counts(self, df: pd.DataFrame) -> np.ndarray:
        """One column per city. A city has the same effect as pickup and as delivery."""
        counts = np.zeros((len(df), len(self.cities_)))
        for end in ("pickup", "delivery"):
            counts[np.arange(len(df)), self.cities_.get_indexer(df[end])] += 1
        return counts

    @staticmethod
    def _lanes(df: pd.DataFrame) -> pd.Series:
        return df["pickup"] + " > " + df["delivery"]

    # ---- fitting --------------------------------------------------------------------------

    def fit(self, df: pd.DataFrame, coords: pd.DataFrame) -> "RateModel":
        self.typical_weight_ = df["weight"].median()
        self.cities_ = pd.Index(sorted(set(df["pickup"]) | set(df["delivery"])))
        self.miles_curve_ = SplineTransformer(6, knots="quantile", include_bias=False, extrapolation="linear")
        self.miles_curve_.fit(np.log(df[["distance"]].to_numpy()))
        self.weight_curve_ = SplineTransformer(8, include_bias=False, extrapolation="linear")
        self.weight_curve_.fit(df[["weight"]].dropna().to_numpy())

        features = self._features(df)
        n = features.shape[1]
        X, y = np.hstack([features, self._city_counts(df)]), np.log(df[TARGET].to_numpy())
        penalty = np.diag(np.r_[np.full(n, 1e-3), np.full(len(self.cities_), self.city_penalty)])

        # Fit, ignore loads far from the prediction, and repeat until the list stops changing.
        keep = np.ones(len(y), bool)
        for _ in range(10):
            coef = np.linalg.solve(X[keep].T @ X[keep] + penalty, X[keep].T @ y[keep])
            error = y - X @ coef
            spread = 1.4826 * np.median(np.abs(error))  # a standard deviation that outliers cannot inflate
            previous, keep = keep, np.abs(error) < self.cutoff * spread
            if "outlier removal" in self.without:
                keep = previous
            if (keep == previous).all():
                break

        self.used_ = keep
        self.coef_ = pd.Series(coef[:n], features.columns)
        self.city_effect_ = self._add_new_cities(pd.Series(coef[n:], self.cities_), coords)

        # Average leftover per lane, pulled towards zero when the lane has few loads.
        leftover = pd.Series(error[keep]).groupby(self._lanes(df).to_numpy()[keep]).agg(["sum", "size"])
        self.lane_effect_ = leftover["sum"] / (leftover["size"] + self.lane_penalty)
        return self

    def _add_new_cities(self, effects: pd.Series, coords: pd.DataFrame) -> pd.Series:
        """Price a new city as the average of its nearest known cities, closest counting most."""
        known, result = coords.loc[effects.index], effects.copy()
        for city, (lat, lon) in coords.drop(index=effects.index).iterrows():
            nearest = miles_between(lat, lon, known["lat"], known["lon"]).nsmallest(self.neighbours)
            result[city] = np.average(effects[nearest.index], weights=1 / (nearest + 25))
        return result

    # ---- prediction -----------------------------------------------------------------------

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        log_rate = self._features(df) @ self.coef_
        log_rate += df["pickup"].map(self.city_effect_) + df["delivery"].map(self.city_effect_)
        if log_rate.isna().any():
            raise ValueError("a city has no known effect and no coordinates")
        if "lanes" not in self.without:
            log_rate += self._lanes(df).map(self.lane_effect_).fillna(0.0)
        return np.exp(log_rate.to_numpy())
