"""
AquaGuard - Unit Tests

Covers core logic in the Lambda data processor and ML training
utilities without requiring live AWS credentials.
"""

import sys
import os

import numpy as np
import pandas as pd
import pytest

# lambda/ can't be imported directly — "lambda" is a Python keyword.
# Add the handler module directory to sys.path instead.
_PROC_DIR = os.path.join(os.path.dirname(__file__), "..", "lambda", "data_processor")
sys.path.insert(0, os.path.abspath(_PROC_DIR))

from handler import (  # noqa: E402
    check_who_violations,
    classify_risk,
    compute_wqi,
    process_record,
)
from ml.train import (  # noqa: E402
    FEATURES,
    TARGET,
    compute_metrics,
    prepare_splits,
    train_logistic_regression,
    train_random_forest,
    train_xgboost_local,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Values kept close to WQI ideal points so the record scores LOW/MEDIUM:
#   conductivity ideal=300, trihalomethanes ideal=40, ph ideal=7, turbidity ideal=2
GOOD_RECORD = {
    "record_id":       "TEST-0000001",
    "timestamp":       "2026-04-10T00:00:00Z",
    "sensor_id":       "SENSOR-001",
    "zone":            "ZONE-01",
    "ph":              7.1,
    "hardness":        185.0,
    "solids":          14000.0,
    "chloramines":     2.6,
    "sulfate":         300.0,
    "conductivity":    305.0,
    "organic_carbon":  13.0,
    "trihalomethanes": 41.0,
    "turbidity":       2.1,
    "data_quality":    "GOOD",
}

BAD_RECORD = {
    **GOOD_RECORD,
    "ph":              5.0,   # below WHO min
    "turbidity":       8.0,   # above WHO max
    "chloramines":     6.0,   # above WHO max
    "trihalomethanes": 100.0,  # above WHO max
}


@pytest.fixture
def sample_df():
    rng = np.random.default_rng(42)
    n   = 400
    data = {feat: rng.uniform(0, 10, n) for feat in FEATURES}
    data["ph"]              = rng.normal(7.0, 0.8, n).clip(4, 10)
    data["turbidity"]       = rng.exponential(2.0, n).clip(0, 10)
    data["chloramines"]     = rng.normal(3.0, 1.0, n).clip(0, 8)
    data["trihalomethanes"] = rng.normal(55.0, 20.0, n).clip(0, 120)
    data["conductivity"]    = rng.normal(350.0, 80.0, n).clip(0, 800)
    data[TARGET] = (rng.random(n) > 0.4).astype(int)
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Lambda processor tests
# ---------------------------------------------------------------------------

class TestComputeWQI:
    def test_ideal_record_low_wqi(self):
        ideal = {
            "ph": 7.0, "turbidity": 2.0, "chloramines": 2.5,
            "trihalomethanes": 40.0, "conductivity": 300.0,
        }
        assert compute_wqi(ideal) == 0.0

    def test_contaminated_record_high_wqi(self):
        wqi_good = compute_wqi(GOOD_RECORD)
        wqi_bad  = compute_wqi(BAD_RECORD)
        assert wqi_bad > wqi_good

    def test_returns_float(self):
        assert isinstance(compute_wqi(GOOD_RECORD), float)


class TestClassifyRisk:
    def test_low(self):
        assert classify_risk(1.0)  == "LOW"

    def test_medium(self):
        assert classify_risk(3.0)  == "MEDIUM"

    def test_high(self):
        assert classify_risk(7.0)  == "HIGH"

    def test_critical(self):
        assert classify_risk(12.0) == "CRITICAL"


class TestWHOViolations:
    def test_good_record_no_violations(self):
        v = check_who_violations(GOOD_RECORD)
        assert sum(v.values()) == 0

    def test_bad_record_has_violations(self):
        v = check_who_violations(BAD_RECORD)
        assert sum(v.values()) >= 3

    def test_keys_have_who_flag_suffix(self):
        v = check_who_violations(GOOD_RECORD)
        assert all(k.endswith("_who_flag") for k in v)


class TestProcessRecord:
    def test_enriched_keys_present(self):
        result = process_record(GOOD_RECORD)
        for key in ("wqi_score", "risk_category", "anomaly_score",
                    "is_anomaly", "potability_predicted", "total_who_violations"):
            assert key in result

    def test_good_water_is_low_risk(self):
        result = process_record(GOOD_RECORD)
        assert result["risk_category"] in ("LOW", "MEDIUM")
        assert result["is_anomaly"] == 0

    def test_contaminated_water_flags_anomaly(self):
        contaminated = {
            **GOOD_RECORD,
            "ph":              4.0,
            "turbidity":       15.0,
            "trihalomethanes": 150.0,
        }
        result = process_record(contaminated)
        assert result["is_anomaly"] == 1
        assert result["risk_category"] in ("HIGH", "CRITICAL")


# ---------------------------------------------------------------------------
# ML training tests
# ---------------------------------------------------------------------------

class TestPrepareSplits:
    def test_split_sizes(self, sample_df):
        train, val, test = prepare_splits(sample_df)
        total = len(train) + len(val) + len(test)
        assert total == len(sample_df.dropna(subset=FEATURES + [TARGET]))
        assert len(test)  > 0
        assert len(val)   > 0
        assert len(train) > len(test)

    def test_no_overlap(self, sample_df):
        train, val, test = prepare_splits(sample_df)
        train_idx = set(train.index)
        val_idx   = set(val.index)
        test_idx  = set(test.index)
        assert train_idx.isdisjoint(val_idx)
        assert train_idx.isdisjoint(test_idx)
        assert val_idx.isdisjoint(test_idx)


class TestComputeMetrics:
    def test_perfect_predictions(self):
        y = [0, 1, 0, 1, 1]
        m = compute_metrics(y, y, model_name="test")
        assert m["accuracy"]  == 1.0
        assert m["precision"] == 1.0
        assert m["f1"]        == 1.0

    def test_auc_included_when_prob_given(self):
        y    = [0, 1, 0, 1, 1]
        prob = [0.1, 0.9, 0.2, 0.8, 0.7]
        m = compute_metrics(y, y, prob, "test")
        assert "auc_roc" in m
        assert 0.0 <= m["auc_roc"] <= 1.0


class TestSklearnModels:
    def test_random_forest_trains(self, sample_df):
        train, val, _ = prepare_splits(sample_df)
        X_tr, y_tr = train[FEATURES].values, train[TARGET].values
        X_v,  y_v  = val[FEATURES].values,   val[TARGET].values
        clf, scaler, metrics = train_random_forest(X_tr, y_tr, X_v, y_v)
        assert metrics["accuracy"] >= 0.45  # synthetic data has no label correlation
        assert clf is not None
        assert scaler is not None

    def test_logistic_regression_trains(self, sample_df):
        train, val, _ = prepare_splits(sample_df)
        X_tr, y_tr = train[FEATURES].values, train[TARGET].values
        X_v,  y_v  = val[FEATURES].values,   val[TARGET].values
        clf, scaler, metrics = train_logistic_regression(X_tr, y_tr, X_v, y_v)
        assert metrics["accuracy"] > 0.4

    def test_xgboost_local_trains(self, sample_df):
        train, val, _ = prepare_splits(sample_df)
        X_tr, y_tr = train[FEATURES].values, train[TARGET].values
        X_v,  y_v  = val[FEATURES].values,   val[TARGET].values
        clf, metrics = train_xgboost_local(X_tr, y_tr, X_v, y_v)
        assert metrics["accuracy"] >= 0.45  # synthetic data has no label correlation
        assert "auc_roc" in metrics
