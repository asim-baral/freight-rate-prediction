"""Run the whole pipeline: validate, train, predict, then check the files with the official scorer."""

import subprocess
import sys

STEPS = [
    ["-m", "src.validate"],
    ["-m", "src.train"],
    ["-m", "src.predict"],
    ["score.py", "--predictions", "validation_predictions.csv",
     "--december-predictions", "data/december_chart_inputs.csv"],
]

for step in STEPS:
    print(f"\n=== python {' '.join(step)}", flush=True)
    subprocess.run([sys.executable, *step], check=True)
