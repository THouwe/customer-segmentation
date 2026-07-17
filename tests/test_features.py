import numpy as np
import pandas as pd
import pytest

from src.features import (
    DEMOGRAPHIC_CATEGORICAL,
    USAGE_FEATURES,
    aggregate_usage,
    encode_demographics,
    scale_usage,
)


@pytest.fixture
def demo_df():
    return pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3", "C4"],
            "household_income": [50_000.0, 120_000.0, 80_000.0, 200_000.0],
            "age": [30, 45, 38, 52],
            "business_type": ["retail", "tech", "retail", "healthcare"],
            "company_size": ["small", "large", "small", "medium"],
            "region": ["west", "west", "midwest", "northeast"],
            "_true_persona": ["a", "b", "a", "c"],
        }
    )


def test_encode_demographics_shape_and_names(demo_df):
    X, names = encode_demographics(demo_df)
    assert X.shape[0] == 4
    assert X.shape[1] == len(names)
    # 2 continuous + one dummy per observed category level
    n_levels = sum(demo_df[c].nunique() for c in DEMOGRAPHIC_CATEGORICAL)
    assert X.shape[1] == 2 + n_levels
    # ignores hidden/id columns entirely
    assert not any("persona" in n or "customer_id" in n for n in names)


def test_encode_demographics_centered(demo_df):
    X, _ = encode_demographics(demo_df)
    # continuous z-scored and dummies centered -> every column mean ~ 0
    assert np.allclose(X.mean(axis=0), 0.0, atol=1e-9)


def test_aggregate_usage_computes_expected_values():
    ref = pd.Timestamp("2026-07-01")
    events = pd.DataFrame(
        {
            "customer_id": ["C1"] * 4 + ["C2"] * 2,
            "event_date": pd.to_datetime(
                [
                    # C1: one 30-minute session, one 10-minute session
                    "2026-06-20 10:00", "2026-06-20 10:30",
                    "2026-06-25 09:00", "2026-06-25 09:10",
                    # C2: one 20-minute session, last login 30 days before ref
                    "2026-06-01 12:00", "2026-06-01 12:20",
                ]
            ),
            "feature_name": ["dashboard", "reports", "dashboard", "dashboard",
                             "exports", "exports"],
            "session_id": ["s1", "s1", "s2", "s2", "s3", "s3"],
            "_true_behavior_segment": ["x"] * 4 + ["y"] * 2,
        }
    )
    out = aggregate_usage(events, reference_date=ref).set_index("customer_id")

    assert out.loc["C1", "features_adopted_count"] == 2
    assert out.loc["C1", "avg_session_length"] == pytest.approx(20.0)  # (30+10)/2
    assert out.loc["C2", "avg_session_length"] == pytest.approx(20.0)
    # ref midnight 2026-07-01 minus 2026-06-01 12:20 = 29 days 11:40
    assert out.loc["C2", "days_since_last_login"] == pytest.approx(29.486, abs=0.01)
    assert out.loc["C1", "_true_behavior_segment"] == "x"
    # sessions_per_week uses the shared observation window for every customer
    window_weeks = (ref - pd.Timestamp("2026-06-01")).days / 7
    assert out.loc["C1", "sessions_per_week"] == pytest.approx(2 / window_weeks)


def test_scale_usage_output():
    usage = pd.DataFrame(
        {
            "sessions_per_week": [1.0, 5.0, 9.0],
            "features_adopted_count": [2, 5, 9],
            "avg_session_length": [10.0, 25.0, 40.0],
            "days_since_last_login": [60.0, 10.0, 1.0],
        }
    )
    X, names = scale_usage(usage)
    assert X.shape == (3, 4)
    assert names == USAGE_FEATURES
    assert np.allclose(X.mean(axis=0), 0.0, atol=1e-9)
