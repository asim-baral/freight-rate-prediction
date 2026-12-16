"""Charts for the report."""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import TARGET, clean, daily_market_index, load_train, load_validation
from .model import START
from .train import MODEL_PATH
from .validate import ORIGINS, OUT

BLUE, RED, GRAY, INK, MUTED, GRID = "#257de0", "#ec4647", "#9c9c9c", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "axes.titlelocation": "left",
                     "axes.titleweight": "bold"})
MONTHS = [f"{pd.Timestamp(2025, m, 1):%b}" for m in range(1, 13)]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180)
    plt.close(fig)


def signal_by_month(loads, rate):
    """Monthly rank correlation between quote_signal and price per mile."""
    prices = loads.assign(price=rate / loads["distance"])
    return pd.Series({m: g["quote_signal"].corr(g["price"], method="spearman")
                      for m, g in prices.groupby(prices["date"].dt.month)})


def quote_signal(train, future, model):
    """Actual rates for Jan-Oct. Nov-Dec rates are unknown, so use the predicted ones."""
    valid = train[model.used_]
    corr = pd.concat([signal_by_month(valid, valid[TARGET]), signal_by_month(future, model.predict(future))])
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    ax.bar(corr.index, corr, width=0.6, color=np.where(corr >= 0, BLUE, RED))
    ax.axhline(0, color=GRAY, lw=0.8)
    for month, value in corr.items():
        up = value >= 0
        ax.annotate(f"{value:+.2f}", (month, value), xytext=(0, 3 if up else -3), textcoords="offset points",
                    ha="center", va="bottom" if up else "top", fontsize=9)
    ax.axvline(10.5, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(corr.index, [*MONTHS[:10], "Nov*", "Dec*"])
    ax.set(ylim=(-1.25, 1.25), ylabel="Rank correlation",
           title="quote_signal vs price per mile: it flips, then has no link",
           xlabel="* compared with the predicted price, because the actual one is unknown")
    save(fig, "quote_signal.png")


def price_level(train, future, model):
    """Daily prices compared with what the same loads would cost on 1 January."""
    def level(loads, rate):
        same_loads = model.predict(loads.assign(date=START, market_index=1.0))
        return pd.Series(rate / same_loads).groupby(loads["date"].to_numpy()).median()

    actual = level(train, train[TARGET].to_numpy())
    fitted = pd.concat([level(train, model.predict(train)), level(future, model.predict(future))])
    base = actual[:"2025-01-31"].mean()

    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    for month in (3, 6, 9, 12):
        start = pd.Timestamp(2025, month, 1)
        ax.axvspan(start, start + pd.offsets.MonthBegin(1), color="#efefef", lw=0)
    ax.plot(actual.index, 100 * (actual / base - 1), "o", ms=3, color=GRAY, label="Actual, each day")
    ax.plot(fitted.index, 100 * (fitted / base - 1), lw=1.8, color=BLUE, label="Model (Nov-Dec is the forecast)")
    ax.axvline(pd.Timestamp("2025-11-01"), color=MUTED, lw=0.8, ls="--")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set(ylabel="Price vs January average (%)", title="Prices climb in quarter-end months (shaded), then drop back")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "price_level.png")


def split():
    rows = [(origin, f"Backtest {i}") for i, origin in enumerate(ORIGINS[:-1], 1)]
    rows += [(ORIGINS[-1], "Confirmation"), (10, "Final model")]
    fig, ax = plt.subplots(figsize=(7.6, 2.2))
    for y, (last, _) in enumerate(rows):
        final = last == 10
        ax.barh(y, last - 0.04, height=0.55, color=BLUE, label="Train" if y == 0 else None)
        ax.barh(y, 1.96, left=last + 0.04, height=0.55, color=GRAY if final else RED,
                label="Predict validation.csv" if final else "Test" if y == 0 else None)
    ax.set_yticks(range(len(rows)), [name for _, name in rows])
    ax.invert_yaxis()
    ax.set_xticks(np.arange(12) + 0.5, MONTHS)
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "split.png")


def main():
    model = joblib.load(MODEL_PATH)
    train, future = (clean(d, daily_market_index(d)) for d in (load_train(), load_validation()))
    quote_signal(train, future, model)
    price_level(train, future, model)
    split()
    print("Wrote 3 charts to reports/")


if __name__ == "__main__":
    main()
