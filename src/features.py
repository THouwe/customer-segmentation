"""Shared feature engineering for both clustering phases.

Demographic side: FAMD-style encoding of mixed categorical/continuous data.
Pure PCA on raw one-hot dummies lets high-cardinality categoricals dominate,
so we use the FAMD weighting scheme: continuous columns are z-scored, and
each one-hot indicator is centered and scaled by 1/sqrt(category frequency).
PCA on that matrix is equivalent to FAMD (Pages 2004), without needing the
``prince`` dependency.

Usage side: aggregates the event log to one row per customer with the four
behavioral features described in the data model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DEMOGRAPHIC_CONTINUOUS = ["household_income", "age"]
DEMOGRAPHIC_CATEGORICAL = ["business_type", "company_size", "region"]
USAGE_FEATURES = [
    "sessions_per_week",
    "features_adopted_count",
    "avg_session_length",
    "days_since_last_login",
]


def encode_demographics(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """FAMD-style encoding of the demographic table.

    Returns the encoded matrix and the feature names. Hidden ``_true_*``
    columns and ``customer_id`` are ignored automatically.

    - continuous: log-transform income (log-normal by construction), z-score
    - categorical: one-hot, center, scale each indicator by 1/sqrt(p_k)
    """
    cont = df[DEMOGRAPHIC_CONTINUOUS].copy()
    cont["household_income"] = np.log(cont["household_income"])
    cont_scaled = StandardScaler().fit_transform(cont)

    blocks = [cont_scaled]
    names = list(DEMOGRAPHIC_CONTINUOUS)
    for col in DEMOGRAPHIC_CATEGORICAL:
        dummies = pd.get_dummies(df[col], prefix=col).astype(float)
        p = dummies.mean(axis=0)          # category frequencies
        weighted = (dummies - p) / np.sqrt(p)
        blocks.append(weighted.to_numpy())
        names.extend(dummies.columns)

    return np.hstack(blocks), names


def aggregate_usage(
    events: pd.DataFrame,
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate the event log to one row per customer.

    Produces: sessions_per_week, features_adopted_count, avg_session_length
    (minutes, from first-to-last event timestamps within each session),
    days_since_last_login. Carries ``_true_behavior_segment`` through when
    present.
    """
    events = events.copy()
    events["event_date"] = pd.to_datetime(events["event_date"])
    if reference_date is None:
        reference_date = events["event_date"].max().normalize() + pd.Timedelta(days=1)

    window_days = (reference_date - events["event_date"].min().normalize()).days
    window_weeks = max(window_days / 7.0, 1e-9)

    session_lengths = (
        events.groupby(["customer_id", "session_id"])["event_date"]
        .agg(lambda s: (s.max() - s.min()).total_seconds() / 60.0)
        .rename("session_length")
        .reset_index()
    )

    agg = events.groupby("customer_id").agg(
        n_sessions=("session_id", "nunique"),
        features_adopted_count=("feature_name", "nunique"),
        last_event=("event_date", "max"),
    )
    agg["sessions_per_week"] = agg["n_sessions"] / window_weeks
    agg["avg_session_length"] = session_lengths.groupby("customer_id")["session_length"].mean()
    agg["days_since_last_login"] = (reference_date - agg["last_event"]).dt.total_seconds() / 86400.0

    out = agg[["sessions_per_week", "features_adopted_count",
               "avg_session_length", "days_since_last_login"]].reset_index()

    if "_true_behavior_segment" in events.columns:
        truth = events.groupby("customer_id")["_true_behavior_segment"].first()
        out = out.merge(truth.reset_index(), on="customer_id")
    return out


def scale_usage(usage: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Z-score the four behavioral features (log1p the skewed rate/recency)."""
    X = usage[USAGE_FEATURES].copy()
    X["sessions_per_week"] = np.log1p(X["sessions_per_week"])
    X["days_since_last_login"] = np.log1p(X["days_since_last_login"])
    return StandardScaler().fit_transform(X), USAGE_FEATURES
