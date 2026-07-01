import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from demand_engine import generate, DemandForecaster, walk_forward, metrics
from demand_engine.features import make_supervised

def test_no_leakage_rollmean_present():
    demand, items = generate(n_per_pattern=10, weeks=40)
    weeks = sorted(demand.week_index.unique())[4:]
    rows, feat = make_supervised(demand, items, weeks)
    # roll_mean must be populated for full-history rows (the bug we fixed)
    assert rows["roll_mean"].notna().mean() > 0.95

def test_every_item_predicted_once():
    demand, items = generate(n_per_pattern=10, weeks=40)
    t = int(demand.week_index.max())
    f = DemandForecaster().fit(demand[demand.week_index < t], items)
    pred = f.predict_week(demand[demand.week_index < t], items, t)
    assert pred["item_id"].is_unique
    assert set(pred["item_id"]) == set(items["item_id"])

def test_methods_match_routing():
    demand, items = generate(n_per_pattern=10, weeks=40)
    t = int(demand.week_index.max())
    f = DemandForecaster().fit(demand[demand.week_index < t], items)
    pred = f.predict_week(demand[demand.week_index < t], items, t)
    m = dict(zip(pred.bucket, pred.method))
    assert m.get("intermittent") == "sba" and m.get("lumpy") == "sba"

def test_metrics_beat_naive_overall():
    demand, items = generate()
    pred = walk_forward(demand, items, horizon=4)
    m = metrics(pred)
    assert m.loc["ALL", "skill_vs_naive"] < 1.0    # the engine beats last-week naive
