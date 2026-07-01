import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from demand_engine import classify as C

def test_adi_cv2_basic():
    assert C.adi([5, 5, 5, 5]) == 1.0
    assert abs(C.cv2([10, 10, 10, 10])) < 1e-9          # no size variation
    assert C.adi([0, 5, 0, 5, 0, 5]) == 2.0             # demand every other week

def test_missing_vs_zero():
    # NaN is excluded from ADI; zeros count as observed no-demand periods
    assert C.adi([np.nan, np.nan, 5, 5]) == 1.0
    assert C.adi([0, 0, 5, 5]) == 2.0

def test_buckets():
    assert C.classify_item([10, 11, 9, 10, 12, 10, 11, 9, 10, 10]) == C.SMOOTH
    assert C.classify_item([0, 0, 5, 0, 0, 5, 0, 0, 0, 5, 0, 5]) == C.INTERMITTENT
    assert C.classify_item([0, 0, 30, 0, 1, 0, 0, 40, 0, 0, 2, 0]) == C.LUMPY
    assert C.classify_item([10, 1, 25, 2, 18, 1, 30, 2, 15, 40]) == C.ERRATIC

def test_cold_start_gate():
    assert C.classify_item([5, 0, 3]) == C.NEW          # too little history
    assert C.classify_item([np.nan] * 10) == C.NEW

def test_routing_table_complete():
    for b in (C.NEW, C.SMOOTH, C.ERRATIC, C.INTERMITTENT, C.LUMPY):
        assert b in C.ROUTING
