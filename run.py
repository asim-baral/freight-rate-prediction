"""Run the whole pipeline: validate, train, predict, score with the official scorer, build the report."""

import subprocess
import sys

STEPS = [
    ["-m", "src.validate"],
    ["-m", "src.train"],
    ["-m", "src.predict"],
    ["score.py", "--predictions", "validation_predictions.csv",
     "--december-predictions", "data/december_chart_inputs.csv"],
    ["-m", "src.figures"],
    ["-m", "src.report"],
]

for step in STEPS:
    print(f"\n=== python {' '.join(step)}", flush=True)
    subprocess.run([sys.executable, *step], check=True)
