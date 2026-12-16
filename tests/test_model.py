import numpy as np
import pandas as pd
import pytest

from src.data import city_coordinates, clean, daily_market_index, load_train, load_validation, quarter_end_ramp
from src.model import RateModel


@pytest.fixture(scope="module")
def data():
    train, future = load_train(), load_validation()
    return (clean(train, daily_market_index(train)), clean(future, daily_market_index(future)),
            city_coordinates(train, future))


@pytest.fixture(scope="module")
def model(data):
    train, _, coords = data
    return RateModel().fit(train, coords)


def test_cleaning_fixes_weights_and_index(data):
    for loads in data[:2]:
        assert (loads["weight"].dropna() > 0).all()
        assert loads["market_index"].notna().all()


def test_climb_only_happens_in_quarter_end_months():
    dates = pd.Series(pd.to_datetime(["2025-11-30", "2025-12-01", "2025-12-31", "2026-01-01"]))
    assert quarter_end_ramp(dates) == pytest.approx([0, 1 / 31, 1, 0])


def test_every_load_gets_a_positive_rate_even_in_new_cities(data, model):
    future = data[1]
    new = (set(future["pickup"]) | set(future["delivery"])) - set(model.cities_)
    assert len(new) == 8
    rates = model.predict(future)
    assert np.isfinite(rates).all() and (rates > 0).all()


def test_new_city_is_priced_within_the_range_of_known_cities(model):
    known = model.city_effect_[model.cities_]
    new = model.city_effect_.drop(model.cities_)
    assert new.between(known.min(), known.max()).all()


def test_quote_signal_is_not_used(data, model):
    future = data[1]
    assert np.array_equal(model.predict(future), model.predict(future.assign(quote_signal=99.0)))


def test_corrupted_rates_barely_move_the_model(data, model):
    train, future, coords = data
    broken = train.copy()
    broken.loc[train.sample(500, random_state=0).index, "posted_rate"] *= 4
    change = RateModel().fit(broken, coords).predict(future) / model.predict(future) - 1
    assert np.abs(change).max() < 0.02


def test_future_rates_do_not_affect_a_backtest(data):
    train, _, coords = data
    past = train["date"] < "2025-09-01"
    changed = train.copy()
    changed.loc[~past, "posted_rate"] *= 100
    before, after = (RateModel().fit(d[past], coords).predict(d[~past]) for d in (train, changed))
    assert np.array_equal(before, after)
