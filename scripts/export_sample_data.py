"""Export the synthetic sample data used by the demo to CSV, for inspection."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from demand_engine import generate

OUT = pathlib.Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)
demand, items = generate(seed=42)  # same seed as run_demo
# demand: long format; missing weeks for new items are left blank (not zero)
demand.to_csv(OUT / "demand_history_sample.csv", index=False)
items.to_csv(OUT / "items_sample.csv", index=False)
print("rows:", len(demand), "items:", len(items))
print("demand columns:", list(demand.columns))
print("items columns:", list(items.columns))
print("missing demand cells (new-item weeks):", int(demand['demand'].isna().sum()))
