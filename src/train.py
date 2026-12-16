"""Fit the final model on all ten labelled months and save it."""

import joblib

from .data import ROOT, city_coordinates, clean, daily_market_index, load_train, load_validation
from .model import RateModel

MODEL_PATH = ROOT / "models" / "rate_model.joblib"


def main():
    train = load_train()
    # The validation file contributes only the locations of the 8 cities missing from training.
    coords = city_coordinates(train, load_validation())
    model = RateModel().fit(clean(train, daily_market_index(train)), coords)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Trained on {model.used_.sum():,} of {len(train):,} loads "
          f"({(~model.used_).sum()} ignored). Saved {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
