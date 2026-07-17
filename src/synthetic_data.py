"""Synthetic data generator for the persona-crosswalk demo.

Generates two CSVs with embedded, controllable ground-truth structure:

- data/raw/customers_demographic.csv : one row per customer, mixed
  categorical/continuous demographic fields, plus a hidden ``_true_persona``
  label used only for validation.
- data/raw/usage_events.csv : event-level product usage log, plus a hidden
  ``_true_behavior_segment`` label (constant per customer).

The key knobs:

- ``--overlap`` (0..1): how much persona-specific distributions are pulled
  toward the global average. 0 = trivially separable clusters, 1 = personas
  are indistinguishable noise.
- ``--correlation-strength`` (0..1): probability that a customer's behavior
  segment is the one canonically mapped from their demographic persona
  (vs. drawn at random). Controls how strong the Phase 3 crosswalk signal is.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ground-truth structure definitions
# ---------------------------------------------------------------------------

BUSINESS_TYPES = ["retail", "professional_services", "healthcare", "tech"]
COMPANY_SIZES = ["small", "medium", "large"]
REGIONS = ["northeast", "southeast", "midwest", "west"]
FEATURES = [
    "dashboard", "reports", "invoicing", "api_access", "team_seats",
    "integrations", "mobile_app", "exports", "alerts", "admin_console",
]

BEHAVIOR_SEGMENTS = ["power_user", "steady_user", "casual_user", "at_risk"]

# Reference "today" for the usage window (90-day observation period).
REFERENCE_DATE = datetime(2026, 7, 1)
WINDOW_DAYS = 90


@dataclass
class Persona:
    """Parameter template for one demographic persona."""

    name: str
    income_log_mean: float          # mean of log(household_income)
    income_log_sd: float
    age_mean: float
    age_sd: float
    business_type_p: list = field(default_factory=list)  # over BUSINESS_TYPES
    company_size_p: list = field(default_factory=list)   # over COMPANY_SIZES
    region_p: list = field(default_factory=list)         # over REGIONS
    behavior: str = "steady_user"   # canonical behavior mapping


# Base templates are deliberately sharp (dominant category ~0.9, tight
# continuous spreads) so that at --overlap 0 the personas are cleanly
# separable; all realistic messiness is injected via the overlap knob.
PERSONAS = [
    Persona(
        name="enterprise_tech",
        income_log_mean=np.log(200_000), income_log_sd=0.15,
        age_mean=36, age_sd=3.5,
        business_type_p=[0.02, 0.02, 0.02, 0.94],
        company_size_p=[0.02, 0.08, 0.90],
        region_p=[0.20, 0.05, 0.05, 0.70],
        behavior="power_user",
    ),
    Persona(
        name="boutique_retail",
        income_log_mean=np.log(45_000), income_log_sd=0.16,
        age_mean=28, age_sd=3.5,
        business_type_p=[0.94, 0.02, 0.02, 0.02],
        company_size_p=[0.92, 0.06, 0.02],
        region_p=[0.10, 0.65, 0.10, 0.15],
        behavior="casual_user",
    ),
    Persona(
        name="healthcare_group",
        income_log_mean=np.log(140_000), income_log_sd=0.15,
        age_mean=50, age_sd=3.5,
        business_type_p=[0.02, 0.02, 0.94, 0.02],
        company_size_p=[0.04, 0.82, 0.14],
        region_p=[0.65, 0.15, 0.10, 0.10],
        behavior="steady_user",
    ),
    Persona(
        name="solo_professional",
        income_log_mean=np.log(95_000), income_log_sd=0.15,
        age_mean=42, age_sd=3.5,
        business_type_p=[0.02, 0.94, 0.02, 0.02],
        company_size_p=[0.94, 0.04, 0.02],
        region_p=[0.30, 0.20, 0.15, 0.35],
        behavior="steady_user",
    ),
    Persona(
        name="regional_agency",
        income_log_mean=np.log(62_000), income_log_sd=0.16,
        age_mean=57, age_sd=3.5,
        business_type_p=[0.20, 0.70, 0.06, 0.04],
        company_size_p=[0.10, 0.86, 0.04],
        region_p=[0.05, 0.10, 0.80, 0.05],
        behavior="at_risk",
    ),
]


@dataclass
class BehaviorSegment:
    """Parameter template for one usage-behavior segment."""

    name: str
    sessions_per_week: float        # Poisson rate
    n_features: tuple               # (low, high) count of adopted features
    session_minutes_mean: float
    session_minutes_sd: float
    recency_days: tuple             # (min, max) days between last login and ref


BEHAVIOR_PARAMS = {
    "power_user": BehaviorSegment("power_user", 9.0, (7, 10), 42, 12, (0, 3)),
    "steady_user": BehaviorSegment("steady_user", 4.0, (4, 7), 25, 8, (0, 10)),
    "casual_user": BehaviorSegment("casual_user", 1.5, (2, 4), 12, 5, (5, 25)),
    # at_risk customers are genuinely dormant: last login 45-85 days ago,
    # so recency separates them from merely-casual users.
    "at_risk": BehaviorSegment("at_risk", 0.6, (1, 3), 8, 4, (45, 85)),
}


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _mix_probs(p: np.ndarray, overlap: float) -> np.ndarray:
    """Blend a persona-specific categorical distribution toward uniform."""
    uniform = np.full_like(p, 1.0 / len(p), dtype=float)
    mixed = (1.0 - overlap) * np.asarray(p, dtype=float) + overlap * uniform
    return mixed / mixed.sum()


def generate_customers(
    n_customers: int,
    n_personas: int,
    overlap: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate the demographic table with a hidden _true_persona column."""
    personas = PERSONAS[:n_personas]
    global_income_log_mean = np.mean([p.income_log_mean for p in personas])
    global_age_mean = np.mean([p.age_mean for p in personas])

    persona_idx = rng.integers(0, len(personas), size=n_customers)
    rows = []
    for i in range(n_customers):
        p = personas[persona_idx[i]]
        # Continuous fields: shrink persona means toward the global mean and
        # widen spread as overlap grows.
        inc_mu = (1 - overlap) * p.income_log_mean + overlap * global_income_log_mean
        inc_sd = p.income_log_sd * (1 + overlap)
        age_mu = (1 - overlap) * p.age_mean + overlap * global_age_mean
        age_sd = p.age_sd * (1 + overlap)

        income = float(np.round(np.exp(rng.normal(inc_mu, inc_sd)), 2))
        age = int(np.clip(np.round(rng.normal(age_mu, age_sd)), 21, 75))

        business = rng.choice(BUSINESS_TYPES, p=_mix_probs(p.business_type_p, overlap))
        size = rng.choice(COMPANY_SIZES, p=_mix_probs(p.company_size_p, overlap))
        region = rng.choice(REGIONS, p=_mix_probs(p.region_p, overlap))

        rows.append(
            {
                "customer_id": f"C{i:05d}",
                "household_income": income,
                "age": age,
                "business_type": business,
                "company_size": size,
                "region": region,
                "_true_persona": p.name,
            }
        )
    return pd.DataFrame(rows)


def assign_behavior_segments(
    customers: pd.DataFrame,
    correlation_strength: float,
    rng: np.random.Generator,
) -> pd.Series:
    """Map each customer to a behavior segment.

    With probability ``correlation_strength`` the customer gets the segment
    canonically mapped from their persona; otherwise a random segment is
    drawn. This makes the Phase 3 crosswalk association tunable.
    """
    persona_to_behavior = {p.name: p.behavior for p in PERSONAS}
    segments = []
    for persona in customers["_true_persona"]:
        if rng.random() < correlation_strength:
            segments.append(persona_to_behavior[persona])
        else:
            segments.append(rng.choice(BEHAVIOR_SEGMENTS))
    return pd.Series(segments, index=customers.index, name="_true_behavior_segment")


def generate_usage_events(
    customers: pd.DataFrame,
    behavior: pd.Series,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate event-level usage rows for each customer over a 90-day window."""
    rows = []
    window_start = REFERENCE_DATE - timedelta(days=WINDOW_DAYS)

    for cust_id, seg_name in zip(customers["customer_id"], behavior):
        seg = BEHAVIOR_PARAMS[seg_name]
        # Sessions only occur before the segment's recency cutoff, so
        # days_since_last_login is (roughly) bounded per segment.
        active_days = WINDOW_DAYS - rng.integers(seg.recency_days[0], seg.recency_days[1] + 1)
        active_days = max(int(active_days), 1)
        n_sessions = rng.poisson(seg.sessions_per_week * active_days / 7.0)
        n_sessions = max(int(n_sessions), 1)

        n_feat = int(rng.integers(seg.n_features[0], seg.n_features[1] + 1))
        adopted = rng.choice(FEATURES, size=n_feat, replace=False)

        day_offsets = rng.integers(0, active_days, size=n_sessions)
        for s, day_off in enumerate(day_offsets):
            session_id = f"{cust_id}-S{s:04d}"
            start = (
                window_start
                + timedelta(days=int(day_off))
                + timedelta(minutes=int(rng.integers(8 * 60, 20 * 60)))
            )
            length_min = max(float(rng.normal(seg.session_minutes_mean, seg.session_minutes_sd)), 1.0)
            n_events = max(int(rng.poisson(length_min / 6.0)), 2)
            # Spread events across the session; first at start, last at end so
            # session length is recoverable from timestamps.
            offsets = np.sort(rng.uniform(0, length_min, size=n_events))
            offsets[0], offsets[-1] = 0.0, length_min
            for off in offsets:
                rows.append(
                    {
                        "customer_id": cust_id,
                        "event_date": start + timedelta(minutes=float(off)),
                        "feature_name": rng.choice(adopted),
                        "session_id": session_id,
                        "_true_behavior_segment": seg_name,
                    }
                )
    events = pd.DataFrame(rows)
    return events.sort_values(["customer_id", "event_date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic persona-crosswalk data")
    parser.add_argument("--n-customers", type=int, default=2000)
    parser.add_argument("--n-personas", type=int, default=5, choices=range(2, 6))
    parser.add_argument("--overlap", type=float, default=0.3,
                        help="0 = clean separation, 1 = pure noise")
    parser.add_argument("--correlation-strength", type=float, default=0.7,
                        help="P(behavior segment follows persona mapping)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    customers = generate_customers(args.n_customers, args.n_personas, args.overlap, rng)
    behavior = assign_behavior_segments(customers, args.correlation_strength, rng)
    events = generate_usage_events(customers, behavior, rng)

    args.outdir.mkdir(parents=True, exist_ok=True)
    customers.to_csv(args.outdir / "customers_demographic.csv", index=False)
    events.to_csv(args.outdir / "usage_events.csv", index=False)

    print(f"Wrote {len(customers)} customers -> {args.outdir / 'customers_demographic.csv'}")
    print(f"Wrote {len(events)} events -> {args.outdir / 'usage_events.csv'}")
    print("\nPersona counts:")
    print(customers["_true_persona"].value_counts().to_string())
    print("\nBehavior segment counts:")
    print(behavior.value_counts().to_string())


if __name__ == "__main__":
    main()
