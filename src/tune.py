"""Search LightGBM settings on the three selection backtests. Sep-Oct is never used here."""

import pandas as pd

from .boosting import Boosting
from .validate import OUT, SELECTION, backtest, prepare

ALONE = [dict(num_leaves=leaves, min_child_samples=minimum, learning_rate=rate, n_estimators=trees, city_names=names)
         for leaves, minimum, rate, trees, names in [
             (15, 40, 0.05, 900, False), (15, 40, 0.05, 2000, False), (31, 40, 0.05, 900, False),
             (31, 100, 0.05, 1500, False), (63, 40, 0.05, 900, False), (63, 40, 0.03, 1500, False),
             (63, 200, 0.05, 900, False), (127, 100, 0.05, 900, False),
             (8, 40, 0.05, 3000, True), (15, 40, 0.05, 2000, True), (15, 40, 0.05, 4000, True), (15, 40, 0.05, 8000, True), (31, 100, 0.05, 1500, True), (63, 40, 0.05, 900, True)]]
COMBINED = [dict(num_leaves=leaves, min_child_samples=minimum, learning_rate=0.03, n_estimators=trees)
            for leaves, minimum, trees in [(4, 200, 200), (15, 200, 100), (15, 200, 200), (15, 200, 500), (31, 100, 300)]]


def main():
    df, coords, bad = prepare()
    rows = []
    for combined, grid in ((False, ALONE), (True, COMBINED)):
        for settings in grid:
            make = {"x": lambda: Boosting(combined=combined, **settings)}
            mape = backtest(make, df, coords, bad, SELECTION)["valid_MAPE"]
            rows.append({"combined": combined, **settings, "mean_MAPE": mape.mean(), "worst_MAPE": mape.max()})
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    table = pd.DataFrame(rows).sort_values(["combined", "mean_MAPE"])
    table.to_csv(OUT / "lightgbm_tuning.csv", index=False)


if __name__ == "__main__":
    main()
