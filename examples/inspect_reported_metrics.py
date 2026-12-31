"""Read reported simulated-data metrics; does not train models or validate outcomes."""
from pathlib import Path
import csv
import math

path = Path(__file__).resolve().parents[1] / "Datasets" / "Fair_reviewer_summary.csv"
with path.open(newline="", encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
assert rows, "No metric rows"
for row in rows:
    nrmse = float(row["Prediction error (NRMSE)"])
    coverage = float(row["95% interval coverage (%)"])
    assert math.isfinite(nrmse) and nrmse >= 0
    assert 0 <= coverage <= 100
    print(f'{row["Model"]}: NRMSE={nrmse:.6f}, coverage={coverage:.2f}%')
print("Reported simulation metrics only; no model retraining or experimental validation.")
