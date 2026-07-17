"""Phase 3: do demographic clusters and behavioral clusters tell one story?

Three complementary tests:

1. Contingency table + chi-square: is there *any* association between the
   two segmentations?
2. Bias-corrected Cramér's V: how *strong* is that association on a 0-1
   scale (0 = independent, 1 = one segmentation determines the other)?
3. Predictive check: can a simple classifier predict a customer's behavior
   cluster from raw demographic features alone, and by how much does it beat
   the majority-class baseline? This is the practical business question —
   "if I know who a customer is, do I know how they'll behave?"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from src.features import encode_demographics


def contingency_table(demo_labels: pd.Series, behavior_labels: pd.Series) -> pd.DataFrame:
    """Cross-tabulate the two cluster assignments (counts)."""
    return pd.crosstab(demo_labels, behavior_labels)


def crosswalk_long(table: pd.DataFrame) -> pd.DataFrame:
    """Long-format crosswalk with expected counts and row percentages."""
    total = table.to_numpy().sum()
    row_sums = table.sum(axis=1)
    col_sums = table.sum(axis=0)
    rows = []
    for d in table.index:
        for b in table.columns:
            count = int(table.loc[d, b])
            expected = float(row_sums[d] * col_sums[b] / total)
            rows.append(
                {
                    "demographic_cluster": d,
                    "behavior_cluster": b,
                    "count": count,
                    "expected_count": round(expected, 1),
                    "pct_of_row": round(100.0 * count / row_sums[d], 1),
                }
            )
    return pd.DataFrame(rows)


def cramers_v(table: pd.DataFrame) -> dict:
    """Chi-square test + bias-corrected Cramér's V (Bergsma 2013)."""
    chi2, p, dof, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    r, k = table.shape
    phi2 = chi2 / n
    # Bias correction: without it V is inflated for small samples/tables.
    phi2corr = max(0.0, phi2 - (r - 1) * (k - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    v = float(np.sqrt(phi2corr / min(rcorr - 1, kcorr - 1)))
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof), "cramers_v": v}


def predictive_check(
    demo_df: pd.DataFrame,
    behavior_labels: pd.Series,
    cv: int = 5,
    seed: int = 42,
) -> dict:
    """Predict behavior cluster from raw demographic features.

    Uses logistic regression on the FAMD-encoded demographics with k-fold
    cross-validation. Reports accuracy vs. the majority-class baseline.
    """
    X, _ = encode_demographics(demo_df)
    y = behavior_labels.to_numpy()
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    acc = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    baseline = float(pd.Series(y).value_counts(normalize=True).max())
    return {
        "cv_accuracy_mean": float(acc.mean()),
        "cv_accuracy_std": float(acc.std()),
        "baseline_accuracy": baseline,
        "lift_over_baseline": float(acc.mean() - baseline),
    }


def run_crosswalk(demo_path: Path, usage_path: Path, seed: int = 42) -> dict:
    """Join the two clustered tables and run all three association tests."""
    demo = pd.read_csv(demo_path)
    usage = pd.read_csv(usage_path)
    merged = demo.merge(
        usage[["customer_id", "behavior_label"]], on="customer_id", how="inner"
    )

    table = contingency_table(merged["cluster_label"], merged["behavior_label"])
    long = crosswalk_long(table)
    assoc = cramers_v(table)
    pred = predictive_check(merged, merged["behavior_label"], seed=seed)

    return {
        "merged": merged,
        "table": table,
        "long": long,
        "association": assoc,
        "predictive": pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 3 crosswalk analysis")
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--usage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = run_crosswalk(args.demo, args.usage, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result["long"].to_csv(args.output, index=False)

    metrics = {"association": result["association"], "predictive": result["predictive"]}
    metrics_path = args.output.with_name(args.output.stem + "_metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2))

    a, p = result["association"], result["predictive"]
    print(f"Wrote {args.output} and {metrics_path}")
    print(f"chi2={a['chi2']:.1f} (p={a['p_value']:.2e}), Cramér's V={a['cramers_v']:.3f}")
    print(f"classifier accuracy={p['cv_accuracy_mean']:.3f} "
          f"vs baseline={p['baseline_accuracy']:.3f} "
          f"(lift {p['lift_over_baseline']:+.3f})")


if __name__ == "__main__":
    main()
