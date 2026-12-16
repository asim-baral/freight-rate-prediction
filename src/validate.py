"""Validation that mimics the real task: train on the past, predict the next two months."""

import numpy as np
import pandas as pd

from .baselines import RatePerMile
from .boosting import Boosting
from .data import ROOT, TARGET, city_coordinates, clean, daily_market_index, load_train
from .model import RateModel

OUT = ROOT / "reports"
# Last training month of each backtest. Models are chosen on the first three;
# the last one (test on Sep-Oct) is the confirmation window.
ORIGINS = [5, 6, 7, 8]
SELECTION = [5, 6, 7]

CANDIDATES = {
    "Rate per mile": RatePerMile,
    "LightGBM": Boosting,
    "Linear": RateModel,
    "Linear + LightGBM": lambda: Boosting(combined=True),
}
ABLATIONS = {f"without {part}": lambda part=part: RateModel(without=[part]) for part in RateModel.PARTS}


def corrupted_labels(df: pd.DataFrame) -> pd.Series:
    """Flag impossible rates, for reporting only. No model is given this flag.

    Valid rates sit within a few percent of a robust fit; corrupted ones are off by 2x or more.
    """
    log_ratio = np.log(df[TARGET] / Boosting().fit(df).predict(df))
    return log_ratio.abs() > 0.5


def metrics(actual: pd.Series, predicted: np.ndarray, bad: pd.Series) -> dict:
    """Errors on every row and on valid labels only. Bias is the median % error."""
    out = {}
    error = predicted - actual
    for name, rows in (("all", np.ones(len(actual), bool)), ("valid", ~bad)):
        out[f"{name}_MAE"] = error[rows].abs().mean()
        out[f"{name}_RMSE"] = np.sqrt((error[rows] ** 2).mean())
        out[f"{name}_MAPE"] = 100 * (error[rows] / actual[rows]).abs().mean()
    out["bias"] = 100 * (error / actual)[~bad].median()
    return out


def score(make, df, coords, bad, train, test) -> dict:
    """Fit on the training rows only, then score the test rows."""
    model = make().fit(df[train], coords)
    return metrics(df.loc[test, TARGET], model.predict(df[test]), bad[test])


def backtest(candidates, df, coords, bad, origins=ORIGINS) -> pd.DataFrame:
    month, rows = df["date"].dt.month, []
    for name, make in candidates.items():
        for origin in origins:
            test = month.isin([origin + 1, origin + 2])
            rows.append({"model": name, "origin": origin,
                         **score(make, df, coords, bad, month <= origin, test)})
    return pd.DataFrame(rows)


def hidden_city_test(candidates, df, coords, bad, groups=8) -> pd.DataFrame:
    """Hide 1/8 of the cities at a time, then predict Sep-Oct loads that touch them."""
    month, rows = df["date"].dt.month, []
    cities = np.random.default_rng(0).permutation(coords.index)
    for hidden in np.array_split(cities, groups):
        touches = df["pickup"].isin(hidden) | df["delivery"].isin(hidden)
        for name, make in candidates.items():
            rows.append({"model": name, **score(make, df, coords, bad,
                                                (month <= 8) & ~touches, (month > 8) & touches)})
    return pd.DataFrame(rows).groupby("model", sort=False).mean().reset_index()


def split_comparison(df, coords, bad) -> pd.DataFrame:
    """Does quote_signal look useful? The answer depends on how the data is split."""
    month = df["date"].dt.month
    held_out = pd.Series(np.random.default_rng(0).random(len(df)) < 0.2, df.index)
    splits = {"Random 80/20": (~held_out, held_out),
              "Train Jan-Jul, test Aug": (month <= 7, month == 8),
              "Train Jan-Aug, test Sep-Oct": (month <= 8, month > 8)}
    rows = []
    for name, (train, test) in splits.items():
        without, with_signal = (
            score(lambda: Boosting(quote_signal=use), df, coords, bad, train, test)["valid_MAPE"]
            for use in (False, True))
        rows.append({"split": name, "without": without, "with_quote_signal": with_signal})
    return pd.DataFrame(rows)


def direction_test(df, coords, bad) -> pd.DataFrame:
    """Could quote_signal be used by detecting its direction each month?

    Train on Jan-Aug, then compare the signal with the model's own predicted price per mile.
    No future rate is used. The signal is rescaled to those predictions and averaged with them.
    """
    month, rows = df["date"].dt.month, []
    model = RateModel().fit(df[month <= 8], coords)
    for m in (9, 10):
        loads = df[(month == m) & ~bad]
        actual, predicted = loads[TARGET] / loads["distance"], model.predict(loads) / loads["distance"]
        signal = np.polyval(np.polyfit(loads["quote_signal"], predicted, 1), loads["quote_signal"])
        error = lambda price: 100 * (price / actual - 1).abs().mean()
        rows.append({"month": m, "correlation": loads["quote_signal"].corr(predicted, method="spearman"),
                     "model_only": error(predicted), "with_signal": error((predicted + signal) / 2)})
    return pd.DataFrame(rows)


def summary(results: pd.DataFrame) -> pd.DataFrame:
    names = {o: f"{pd.Timestamp(2025, o + 1, 1):%b}-{pd.Timestamp(2025, o + 2, 1):%b}" for o in ORIGINS}
    table = results.pivot(index="model", columns="origin", values="valid_MAPE")
    table["selection mean"] = table[SELECTION].mean(axis=1)
    table["mean"] = table[ORIGINS].mean(axis=1)
    return table.rename(columns=names).loc[results["model"].unique()]


def prepare():
    raw = load_train()
    df = clean(raw, daily_market_index(raw))
    OUT.mkdir(exist_ok=True)
    return df, city_coordinates(raw), corrupted_labels(df)


def main():
    df, coords, bad = prepare()
    print(f"Corrupted labels: {bad.sum()} of {len(df):,} ({bad.mean():.1%})")

    results = backtest(CANDIDATES, df, coords, bad)
    results.to_csv(OUT / "backtest.csv", index=False)
    print("\nMAPE (%) on valid labels, by test period\n" + summary(results).round(2).to_string())
    print("\nBias (%)\n" + results.pivot(index="model", columns="origin", values="bias").round(2).to_string())
    last = results[results["origin"] == ORIGINS[-1]].drop(columns="origin")
    print("\nConfirmation window, Sep-Oct\n" + last.round(2).to_string(index=False))

    parts = backtest({"full model": RateModel, **ABLATIONS}, df, coords, bad)
    parts.to_csv(OUT / "ablation.csv", index=False)
    print("\nLinear model with one part removed, MAPE (%)\n" + summary(parts).round(2).to_string())

    cities = hidden_city_test(CANDIDATES, df, coords, bad)
    cities.to_csv(OUT / "hidden_cities.csv", index=False)
    print("\nLoads touching hidden cities, Sep-Oct\n"
          + cities[["model", "valid_MAPE", "bias"]].round(2).to_string(index=False))

    splits = split_comparison(df, coords, bad)
    splits.to_csv(OUT / "split_comparison.csv", index=False)
    print("\nLightGBM MAPE (%) with and without quote_signal\n" + splits.round(2).to_string(index=False))

    direction = direction_test(df, coords, bad)
    direction.to_csv(OUT / "direction_test.csv", index=False)
    print("\nLinear model with quote_signal's direction detected, MAPE (%)\n"
          + direction.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
