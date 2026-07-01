import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from demand_engine.models import croston, sba

def test_croston_constant_rate():
    # demand of 4 every 2 weeks -> rate ~2 per week
    y = [0, 4, 0, 4, 0, 4, 0, 4]
    assert 1.5 < croston(y) < 2.5

def test_sba_is_biased_below_croston():
    y = [0, 0, 5, 0, 0, 6, 0, 0, 5]
    assert sba(y) < croston(y)

def test_all_zero_is_zero():
    assert croston([0, 0, 0]) == 0.0
