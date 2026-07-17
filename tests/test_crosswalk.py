import numpy as np
import pandas as pd
import pytest

from src.crosswalk import (
    contingency_table,
    cramers_v,
    crosswalk_long,
    predictive_check,
)


def test_contingency_table_counts():
    demo = pd.Series([0, 0, 1, 1, 1])
    beh = pd.Series(["a", "a", "b", "b", "a"])
    table = contingency_table(demo, beh)
    assert table.loc[0, "a"] == 2
    assert table.loc[1, "b"] == 2
    assert table.to_numpy().sum() == 5


def test_crosswalk_long_row_pct_and_expected():
    table = pd.DataFrame({"a": [30, 10], "b": [10, 50]}, index=[0, 1])
    long = crosswalk_long(table)
    row0a = long[(long["demographic_cluster"] == 0) & (long["behavior_cluster"] == "a")].iloc[0]
    assert row0a["count"] == 30
    assert row0a["pct_of_row"] == 75.0
    # expected under independence: row_total * col_total / n = 40*40/100
    assert row0a["expected_count"] == pytest.approx(16.0)
    # each row's percentages sum to 100
    sums = long.groupby("demographic_cluster")["pct_of_row"].sum()
    assert np.allclose(sums, 100.0)


def test_cramers_v_perfect_association():
    demo = pd.Series([0] * 50 + [1] * 50)
    beh = pd.Series(["a"] * 50 + ["b"] * 50)
    result = cramers_v(contingency_table(demo, beh))
    assert result["cramers_v"] > 0.9
    assert result["p_value"] < 0.001


def test_cramers_v_independent():
    rng = np.random.default_rng(0)
    demo = pd.Series(rng.integers(0, 3, size=1000))
    beh = pd.Series(rng.integers(0, 4, size=1000))
    result = cramers_v(contingency_table(demo, beh))
    assert result["cramers_v"] < 0.1


def _demo_frame(n, rng):
    return pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(n)],
            "household_income": rng.lognormal(11, 0.4, size=n),
            "age": rng.integers(25, 60, size=n),
            "business_type": rng.choice(["retail", "tech"], size=n),
            "company_size": rng.choice(["small", "large"], size=n),
            "region": rng.choice(["west", "midwest"], size=n),
        }
    )


def test_predictive_check_beats_baseline_when_predictable():
    rng = np.random.default_rng(0)
    df = _demo_frame(400, rng)
    # behavior almost fully determined by business_type
    y = pd.Series(np.where(df["business_type"] == "tech", 1, 0))
    flip = rng.random(400) < 0.05
    y[flip] = 1 - y[flip]
    result = predictive_check(df, y, cv=3)
    assert result["cv_accuracy_mean"] > 0.85
    assert result["lift_over_baseline"] > 0.2


def test_predictive_check_no_lift_when_random():
    rng = np.random.default_rng(0)
    df = _demo_frame(400, rng)
    y = pd.Series(rng.integers(0, 3, size=400))
    result = predictive_check(df, y, cv=3)
    assert result["lift_over_baseline"] < 0.08  # chance-level noise only
