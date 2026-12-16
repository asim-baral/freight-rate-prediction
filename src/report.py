"""Build report.pdf. Model scores are read from the files written by validate.py."""

import joblib
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .data import ROOT, TARGET, clean, daily_market_index, load_train, load_validation
from .figures import signal_by_month
from .predict import DECEMBER
from .train import MODEL_PATH
from .validate import ORIGINS, OUT

STYLES = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=STYLES["BodyText"], fontSize=9.5, leading=13, spaceAfter=5)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.5, leading=10.8, spaceAfter=0)
TITLE = ParagraphStyle("title", parent=STYLES["Title"], fontSize=18, alignment=0, spaceAfter=6)
HEADING = ParagraphStyle("heading", parent=STYLES["Heading2"], fontSize=12.5, spaceBefore=8, spaceAfter=4)


def text(content):
    return Paragraph(content, BODY)


def image(path, width=16.4):
    picture = Image(str(path))
    picture.drawHeight, picture.drawWidth = picture.imageHeight * width * cm / picture.imageWidth, width * cm
    return picture


def table(header, rows, widths, bold_row=None):
    cells = [[Paragraph(f"<b>{c}</b>", CELL) for c in header]]
    cells += [[Paragraph(f"<b>{c}</b>" if i == bold_row else str(c), CELL) for c in row] for i, row in enumerate(rows)]
    result = Table(cells, colWidths=[w * cm for w in widths], repeatRows=1)
    result.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f3f3f3")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return result


def main():
    results = pd.read_csv(OUT / "backtest.csv")
    mape = results.pivot(index="model", columns="origin", values="valid_MAPE").loc[results["model"].unique()]
    mean = mape.mean(axis=1)
    final = results[results["origin"] == ORIGINS[-1]].set_index("model").loc["Linear"]
    first_bias = results[results["origin"] == ORIGINS[0]].set_index("model").loc["Linear", "bias"]
    parts = pd.read_csv(OUT / "ablation.csv").groupby("model")["valid_MAPE"].mean()
    cities = pd.read_csv(OUT / "hidden_cities.csv").set_index("model")["valid_MAPE"]
    splits = pd.read_csv(OUT / "split_comparison.csv").set_index("split")
    random, august, autumn = (splits.loc[name] for name in splits.index)
    december = pd.read_csv(DECEMBER, parse_dates=["date"]).set_index("date")["predicted_rate"]

    wednesdays = 100 * (december["2025-12-31"] / december["2025-12-03"] - 1)

    model, train = joblib.load(MODEL_PATH), load_train()
    train = clean(train, daily_market_index(train))
    october = model.used_ & (train["date"].dt.month == 10).to_numpy()
    october_gap = 100 * (train[TARGET] / model.predict(train) - 1)[october].median()
    future = load_validation()
    future_link = signal_by_month(future, model.predict(clean(future, daily_market_index(future))))
    september, october_test = pd.read_csv(OUT / "direction_test.csv").itertuples(index=False)
    c = model.coef_
    climb = [100 * (np.exp(v) - 1) for v in (c["climb"], c["climb"] + c["climb x reefer"], c["climb"] + c["climb x flatbed"])]

    headline = [["All loads", f"${final.all_MAE:.0f}", f"${final.all_RMSE:.0f}", f"{final.all_MAPE:.2f}%", "-"],
                ["Without corrupted rates", f"${final.valid_MAE:.0f}", f"${final.valid_RMSE:.0f}",
                 f"{final.valid_MAPE:.2f}%", f"{final.bias:+.2f}%"]]
    issues = [
        ["quote_signal is unreliable", "Nearly a copy of rate per mile in most months, but the direction flips. No link in August, November or December", "Not used"],
        ["Corrupted rates", "About 1.4% of rates are less than half or more than double the expected value", "Ignored when fitting; kept in the 'all loads' scores"],
        ["Negative weights", "292 training and 145 validation loads, priced like the same positive weight", "Minus sign removed"],
        ["Missing values", "Weight: 300 and 165. Market index: 374 and 249 (training and validation)", "Median training weight; same-day average index"],
        ["8 new cities", "1,447 validation loads (12%) touch a city that is not in training", "Average of the 4 nearest known cities"],
        ["Shifted coordinates", "Some cities are misplaced (Baltimore is in the Atlantic), but each city always has the same position", "Used only to find nearby cities"]]
    comparison = [[name, *[f"{v:.2f}" for v in mape.loc[name]], f"{mean[name]:.2f}"] for name in mape.index]
    removed = [[name.removeprefix("without ").capitalize(), f"{value:.2f}"] for name, value in
               parts.drop("full model").sort_values(ascending=False).items()]
    half = (len(removed) + 1) // 2
    pairs = [[*left, *(removed[half + i] if half + i < len(removed) else ["", ""])] for i, left in enumerate(removed[:half])]

    story = [
        Paragraph("Freight Rate Prediction", TITLE),
        text(f"My model predicts future loads with an average error (MAPE) of <b>{final.valid_MAPE:.2f}%</b> on valid rates, or "
             f"{final.all_MAPE:.2f}% with corrupted rates included. This is for September-October, after training on January-August. "
             f"Over four tests on future months it averages {mean['Linear']:.2f}%, against {mean['LightGBM']:.2f}% for a tuned LightGBM "
             f"and {mean['Rate per mile']:.2f}% for a simple rate-per-mile rule."),
        table(["September-October", "MAE", "RMSE", "MAPE", "Median error"], headline, [5.6, 2.6, 2.6, 2.6, 3]),

        Paragraph("1. How I split and validated the data", HEADING),
        text("Every load in validation.csv comes after the training period, so I tested the model the same way: train on the past, "
             "then predict the next two months. I repeated this four times. I chose the model on the first three tests and used "
             "September-October to confirm the choice. City and lane effects, typical weights and outlier limits are learned from "
             "the training months of each test only. The final model is trained on all ten months."),
        image(OUT / "split.png"),
        text(f"<b>Why not a random split?</b> It mixes future days into training and hides problems. With a random split, adding "
             f"quote_signal improves LightGBM from {random['without']:.2f}% to {random['with_quote_signal']:.2f}%. But training on "
             f"January-July and testing on August, it worsens from {august['without']:.2f}% to {august['with_quote_signal']:.2f}%. "
             f"In September-October it changed little ({autumn['without']:.2f}% to {autumn['with_quote_signal']:.2f}%)."),
        image(OUT / "quote_signal.png", 14.6),
        text(f"<b>Could its direction be detected?</b> Yes, by comparing it with the model's own predictions. That lowers the error in "
             f"September ({september.model_only:.2f}% to {september.with_signal:.2f}%) and October ({october_test.model_only:.2f}% to "
             f"{october_test.with_signal:.2f}%). But in November and December the correlation with predicted prices is "
             f"{future_link[11]:.2f} and {future_link[12]:.2f}, and there is no link to distance either. August looked the same, and there "
             "it had no link to actual rates. With nothing to use in the months that matter, I left it out."),
        text(f"<b>New cities.</b> I also hid groups of cities from training and predicted September-October loads that touch them. "
             f"The error was {cities['Linear']:.2f}%, against {cities['LightGBM']:.2f}% for LightGBM."),
        text("<b>A limit of this setup.</b> I explored all ten months before settling on the features, so September-October is a "
             "confirmation, not a completely untouched test."),

        KeepTogether([Paragraph("2. Data problems and fixes", HEADING),
                      table(["Problem", "What I found", "Fix"], issues, [3.7, 7.6, 5.1])]),

        Paragraph("3. The model", HEADING),
        text("The model is a linear regression on the logarithm of the rate, so each effect works as a percentage. It includes curves "
             "for distance and weight, equipment, the market index, a weekday pattern, a trend, a quarter-end climb, and effects for "
             "cities and lanes. Two things make it robust: it repeatedly drops loads far from its prediction and refits, and it keeps "
             "effects small for cities and lanes with little data."),
        text("To replace the linear model, a more complex one had to win all four tests and by at least 0.05 points on average. "
             f"Correcting the linear model with LightGBM won all four, but only by {mean['Linear'] - mean['Linear + LightGBM']:.3f} points, "
             "so I kept the simpler model. LightGBM alone was behind in every test. MAPE (%) on valid rates:"),
        table(["Model", "Jun-Jul", "Jul-Aug", "Aug-Sep", "Sep-Oct", "Average"], comparison, [5.4, 2.2, 2.2, 2.2, 2.2, 2.2],
              bold_row=list(mape.index).index("Linear")),
        Spacer(1, 6),
        KeepTogether([
            text(f"<b>The quarter-end climb</b> is the easiest pattern to miss. Prices rise through March, June and September, then "
                 f"drop back on the 1st of the next month. By the last day the rise is about {climb[0]:.0f}% for Dry Van, {climb[1]:.0f}% for "
                 f"Reefer and {climb[2]:.0f}% for Flatbed. In the first test the model had seen only one quarter-end, March, and still "
                 f"predicted June-July with a median error of {first_bias:+.2f}%."),
            image(OUT / "price_level.png", 15.6)]),
        KeepTogether([
            text(f"<b>Does each part help?</b> Average MAPE (%) after removing one part. The full model scores {parts['full model']:.2f}%."),
            table(["Removed", "MAPE", "Removed", "MAPE"], pairs, [5.8, 2.4, 5.8, 2.4])]),

        KeepTogether([
            Paragraph("4. December prediction", HEADING),
            image(ROOT / "scorer_results" / "candidate_december.png", 15.6),
            text(f"The predicted rate from Lexington to Fort Wayne goes from ${december.iloc[0]:.0f} on December 1 to "
                 f"${december.iloc[-1]:.0f} on December 31. It comes from the same saved model as validation_predictions.csv. "
                 f"The waves are the weekly pattern, highest on Thursdays. Comparing Wednesdays only, the rate rises {wednesdays:.0f}% "
                 "from December 3 to 31, mostly because of the quarter-end climb. "
                 "The December file has no market index, so I used each day's average from validation.csv. These are inputs, not rates."),
            text(f"<b>Christmas Day looks high (${december['2025-12-25']:.0f}) because it falls on a Thursday.</b> The training data has no "
                 "November or December, so I could not measure a holiday effect and did not add one.")]),

        Paragraph("5. Limits and monitoring", HEADING),
        text("The forecast assumes that the trend continues and that December behaves like the three earlier quarter-ends. "
             f"October prices are already about {october_gap:.1f}% above the model, so November and December may come out slightly low. "
             "A correction based on recent months did not improve the tests, so I left it out. My tests also use the actual market "
             "index for the months being predicted. In real use it would have to be forecast, so errors would be higher. Corrupted rates cannot be predicted, "
             "and they make up most of the RMSE on all loads."),
        text("In production I would watch three things: the weekly median error, the share of loads with new cities, and each "
             "feature's monthly link to the rate, which would have caught quote_signal."),
    ]
    SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4, title="Freight Rate Prediction", invariant=1,
                      leftMargin=2.3 * cm, rightMargin=2.3 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm).build(story)
    print("Wrote report.pdf")


if __name__ == "__main__":
    main()
