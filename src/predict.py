"""Predict validation.csv and the December chart rows with the same saved model."""

import joblib
import pandas as pd

from .data import DATA, ROOT, clean, daily_market_index, load_validation
from .train import MODEL_PATH

DECEMBER = DATA / "december_chart_inputs.csv"


def main():
    model = joblib.load(MODEL_PATH)
    loads = load_validation()
    daily_index = daily_market_index(loads)

    rates = pd.Series(model.predict(clean(loads, daily_index)), index=loads["load_id"])
    output = pd.read_csv(DATA / "validation_predictions_template.csv")
    output["predicted_rate"] = output["load_id"].map(rates).round(2)
    output.to_csv(ROOT / "validation_predictions.csv", index=False)

    # The December rows have no market_index, so each day uses the average of the index values
    # supplied in validation.csv for that day. These are inputs, not rates.
    december = pd.read_csv(DECEMBER)
    inputs = clean(december.assign(date=pd.to_datetime(december["date"])), daily_index)
    december["predicted_rate"] = model.predict(inputs).round(2)
    december.to_csv(DECEMBER, index=False)
    print(f"Wrote {len(output):,} validation and {len(december)} December predictions")


if __name__ == "__main__":
    main()
