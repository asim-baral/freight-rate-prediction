# Freight Rate Prediction

This project predicts `posted_rate` for 12,000 loads in November and December 2025, using loads from January to October 2025.

The approach and results are explained in [`report.pdf`](report.pdf). The original task is in [`Freight_Rate_ML_Assessment.pdf`](Freight_Rate_ML_Assessment.pdf).

## Setup

Developed with Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run

```bash
python run.py
```

This takes about 4 minutes. It runs the validation tests, trains the model, writes the predictions, runs the official scorer and builds the report.

| Output | Contents |
|---|---|
| `validation_predictions.csv` | Predictions for the 12,000 validation loads |
| `data/december_chart_inputs.csv` | December predictions, in the `predicted_rate` column |
| `scorer_results/candidate_december.png` | December chart |
| `report.pdf`, `reports/` | Report, charts and validation scores |

To check only the submitted files:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

To run the tests: `python -m pytest`. To repeat the LightGBM settings search (about 6 minutes): `python -m src.tune`.

## Results

Average error (MAPE) when training on past months and predicting the next two, leaving out corrupted rates:

| Model | Average of 4 tests | September-October |
|---|---|---|
| Rate per mile | 4.13% | 3.68% |
| Tuned LightGBM | 1.83% | 1.92% |
| **Linear model (final)** | **1.33%** | **1.39%** |
| Linear model + LightGBM | 1.32% | 1.37% |

With corrupted rates included, the final model's September-October error is 3.91% (MAE $88, RMSE $629).

## Key decisions

- **Test on future months only.** The validation loads all come after the training period.
- **Leave out `quote_signal`.** It looks like the best feature, but its link to the rate flips between months, and in November and December it has no link to the predicted prices at all.
- **Model the quarter-end climb.** Prices rise through March, June and September, then drop back. December gets the same climb.
- **Ignore corrupted rates when fitting.** About 1.4% are wrong by a factor of two or more. Scores are reported with and without them.
- **Price new cities from their nearest known cities.** 12% of validation loads touch a city that is not in training.
- **Keep the simpler model.** Adding LightGBM improved the error by only 0.01 points.

## Code

| File | Purpose |
|---|---|
| `src/data.py` | Loading and cleaning |
| `src/model.py` | Final model |
| `src/baselines.py`, `src/boosting.py` | Models used for comparison |
| `src/validate.py`, `src/tune.py` | Validation tests and LightGBM settings search |
| `src/train.py`, `src/predict.py` | Final training and predictions |
| `src/figures.py`, `src/report.py` | Charts and report |
| `tests/` | Automated tests |
