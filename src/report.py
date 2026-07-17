"""Render the final plain-language summary report and its figures.

Reads the processed outputs (clustered CSVs + metrics JSONs written by
``src.clustering`` and ``src.crosswalk``) and produces:

- report/figures/*.png : cluster scatter, contingency heatmap, profile bars
- report/summary.md : a deck-style write-up a non-technical reader can follow
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from src.features import USAGE_FEATURES, encode_demographics

sns.set_theme(style="whitegrid")

PROCESSED = Path("data/processed")
FIGURES = Path("report/figures")


# ---------------------------------------------------------------------------
# Profiling & naming
# ---------------------------------------------------------------------------

def profile_demographic_clusters(demo: pd.DataFrame) -> pd.DataFrame:
    """Per-cluster medians/modes used for naming and the report table."""
    rows = []
    for c, grp in demo.groupby("cluster_label"):
        rows.append(
            {
                "cluster": c,
                "n": len(grp),
                "median_income": grp["household_income"].median(),
                "median_age": grp["age"].median(),
                "top_business_type": grp["business_type"].mode()[0],
                "top_company_size": grp["company_size"].mode()[0],
                "top_region": grp["region"].mode()[0],
            }
        )
    return pd.DataFrame(rows).set_index("cluster")


def name_demographic_cluster(row: pd.Series, income_terciles: tuple) -> str:
    """Human-readable persona name, e.g. 'high-income large tech firms'."""
    lo, hi = income_terciles
    band = "high-income" if row["median_income"] >= hi else (
        "mid-income" if row["median_income"] >= lo else "lower-income")
    biz = row["top_business_type"].replace("_", " ")
    return f"{band} {row['top_company_size']} {biz}"


def profile_behavior_clusters(usage: pd.DataFrame) -> pd.DataFrame:
    return usage.groupby("behavior_label")[USAGE_FEATURES].median().assign(
        n=usage.groupby("behavior_label").size()
    )


def name_behavior_cluster(row: pd.Series, medians: pd.Series) -> str:
    """Name from the two most business-meaningful axes: intensity + recency."""
    if row["days_since_last_login"] > 30:
        return "dormant / churn-risk"
    if row["sessions_per_week"] >= 2 * medians["sessions_per_week"]:
        return "power users"
    if row["sessions_per_week"] >= medians["sessions_per_week"]:
        return "steady core users"
    return "light-touch users"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_cluster_scatter(demo: pd.DataFrame, path: Path) -> None:
    X, _ = encode_demographics(demo)
    coords = PCA(n_components=2, random_state=42).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1],
                    hue=demo["cluster_label"].astype(str),
                    palette="deep", s=14, alpha=0.6, ax=ax)
    ax.set(title="Demographic clusters (FAMD/PCA projection)",
           xlabel="Component 1", ylabel="Component 2")
    ax.legend(title="cluster")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_contingency_heatmap(crosswalk: pd.DataFrame, demo_names: dict,
                            behavior_names: dict, path: Path) -> None:
    pivot = crosswalk.pivot(index="demographic_cluster",
                            columns="behavior_cluster", values="pct_of_row")
    pivot.index = [demo_names.get(i, str(i)) for i in pivot.index]
    pivot.columns = [behavior_names.get(c, str(c)) for c in pivot.columns]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="Blues",
                cbar_kws={"label": "% of persona"}, ax=ax)
    ax.set(title="Where each persona lands behaviorally (% of row)",
           xlabel="behavior segment", ylabel="demographic persona")
    ax.tick_params(axis="x", rotation=20)
    plt.setp(ax.get_xticklabels(), ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_behavior_profiles(usage: pd.DataFrame, behavior_names: dict, path: Path) -> None:
    prof = usage.groupby("behavior_label")[USAGE_FEATURES].median()
    prof.index = [behavior_names.get(i, str(i)) for i in prof.index]
    # Normalize each feature 0-1 so the four scales are comparable on one chart.
    norm = (prof - prof.min()) / (prof.max() - prof.min() + 1e-12)
    fig, ax = plt.subplots(figsize=(9, 5))
    norm.plot(kind="bar", ax=ax)
    ax.set(title="Behavior segment profiles (median, normalized 0-1)",
           ylabel="relative level", xlabel="")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="feature", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def _strength_word(v: float) -> str:
    if v >= 0.5:
        return "strong"
    if v >= 0.3:
        return "moderate"
    if v >= 0.15:
        return "weak"
    return "negligible"


def build_report(output: Path) -> None:
    demo = pd.read_csv(PROCESSED / "demographic_clustered.csv")
    usage = pd.read_csv(PROCESSED / "usage_clustered.csv")
    crosswalk = pd.read_csv(PROCESSED / "crosswalk_table.csv")
    demo_metrics = json.loads((PROCESSED / "demographic_clustered_metrics.json").read_text())
    usage_metrics = json.loads((PROCESSED / "usage_clustered_metrics.json").read_text())
    cw_metrics = json.loads((PROCESSED / "crosswalk_table_metrics.json").read_text())

    # Names
    demo_prof = profile_demographic_clusters(demo)
    terciles = tuple(demo["household_income"].quantile([0.33, 0.67]))
    demo_names = {c: name_demographic_cluster(r, terciles) for c, r in demo_prof.iterrows()}
    beh_prof = profile_behavior_clusters(usage)
    medians = usage[USAGE_FEATURES].median()
    behavior_names = {c: name_behavior_cluster(r, medians) for c, r in beh_prof.iterrows()}

    # Figures
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_cluster_scatter(demo, FIGURES / "demographic_clusters_pca.png")
    fig_contingency_heatmap(crosswalk, demo_names, behavior_names,
                            FIGURES / "crosswalk_heatmap.png")
    fig_behavior_profiles(usage, behavior_names, FIGURES / "behavior_profiles.png")

    assoc = cw_metrics["association"]
    pred = cw_metrics["predictive"]
    v = assoc["cramers_v"]
    strength = _strength_word(v)
    lift = pred["lift_over_baseline"]

    # Strongest persona -> behavior pairings (top row-percentage per persona)
    top_pairs = (crosswalk.sort_values("pct_of_row", ascending=False)
                 .groupby("demographic_cluster").head(1)
                 .sort_values("pct_of_row", ascending=False))

    lines: list[str] = []
    add = lines.append
    add("# Who our customers are, how they behave, and whether those two stories agree")
    add("")
    add(f"*Generated {date.today().isoformat()} — synthetic demo data, "
        f"{len(demo):,} customers.*")
    add("")
    add("## The one-paragraph answer")
    add("")
    add(f"We segmented customers two independent ways: by **who they are** "
        f"(income, age, business type, company size, region) and by **what they do** "
        f"(how often and how deeply they use the product). The two segmentations "
        f"show a **{strength} association** (Cramér's V = {v:.2f}; "
        f"chi-square p {'< 0.001' if assoc['p_value'] < 0.001 else f'= {assoc['p_value']:.3f}'}). "
        f"Knowing a customer's demographic profile lets a simple model predict their "
        f"behavior segment with {pred['cv_accuracy_mean']:.0%} accuracy, versus "
        f"{pred['baseline_accuracy']:.0%} from always guessing the most common segment "
        f"({lift:+.0%} lift). Demographics are informative about behavior — but not "
        f"deterministic, so behavior-based signals still add real information.")
    add("")

    add("## Phase 1 — Demographic personas")
    add("")
    add(f"Clustering the demographic table found **{demo_metrics['best_k']} personas**. "
        f"They are stable: refitting on random 80% subsamples reproduces the same "
        f"grouping (mean ARI {demo_metrics['stability']['mean_ari']:.2f} on a 0-1 scale, "
        f"where 1 = identical). Because this demo uses synthetic data with known "
        f"ground truth, we can also confirm the pipeline recovered the embedded "
        f"personas (recovery ARI {demo_metrics['recovery_ari']:.2f}).")
    add("")
    add("| Persona | Customers | Median income | Median age | Typical business | Typical size |")
    add("|---|---|---|---|---|---|")
    for c, r in demo_prof.iterrows():
        add(f"| **{demo_names[c]}** | {int(r['n']):,} | ${r['median_income']:,.0f} "
            f"| {r['median_age']:.0f} | {r['top_business_type'].replace('_', ' ')} "
            f"| {r['top_company_size']} |")
    add("")
    add("![Demographic clusters](figures/demographic_clusters_pca.png)")
    add("")

    add("## Phase 2 — Behavioral segments")
    add("")
    add(f"Aggregating 90 days of usage events per customer (session frequency, "
        f"breadth of feature adoption, session length, recency) and clustering "
        f"found **{usage_metrics['best_k']} behavioral segments** "
        f"(stability ARI {usage_metrics['stability']['mean_ari']:.2f}, "
        f"ground-truth recovery ARI {usage_metrics['recovery_ari']:.2f}).")
    add("")
    add("| Segment | Customers | Sessions/week | Features used | Avg session (min) | Days since login |")
    add("|---|---|---|---|---|---|")
    for c, r in beh_prof.iterrows():
        add(f"| **{behavior_names[c]}** | {int(r['n']):,} | {r['sessions_per_week']:.1f} "
            f"| {r['features_adopted_count']:.0f} | {r['avg_session_length']:.0f} "
            f"| {r['days_since_last_login']:.0f} |")
    add("")
    add("![Behavior profiles](figures/behavior_profiles.png)")
    add("")

    add("## Phase 3 — Do the two stories agree?")
    add("")
    add("Each cell below shows where a persona's customers land behaviorally "
        "(rows sum to 100%).")
    add("")
    add("![Crosswalk heatmap](figures/crosswalk_heatmap.png)")
    add("")
    add("Strongest pairings:")
    add("")
    for _, r in top_pairs.iterrows():
        dn = demo_names.get(r["demographic_cluster"], r["demographic_cluster"])
        bn = behavior_names.get(r["behavior_cluster"], r["behavior_cluster"])
        add(f"- **{dn}** → **{bn}** ({r['pct_of_row']:.0f}% of that persona, "
            f"{r['count']:.0f} customers vs. {r['expected_count']:.0f} expected if independent)")
    add("")

    add("## What we recommend testing next")
    add("")
    add(f"**Hypothesis for the survey/interview phase:** the association is {strength} "
        f"but far from perfect — a meaningful share of each persona behaves "
        f"*against type*. We hypothesize that the off-diagonal customers (e.g. "
        f"members of a high-engagement persona who are dormant) differ on something "
        f"we can't see in demographics or usage logs: role of the buyer vs. the "
        f"end user, onboarding experience, or a champion leaving the company. "
        f"Interviews should oversample these off-diagonal customers and probe why "
        f"their usage doesn't match their profile — that's where the most "
        f"actionable retention insight is likely to be.")
    add("")
    add("## Methods appendix (one paragraph)")
    add("")
    add("Demographics were encoded FAMD-style (z-scored continuous features; "
        "frequency-weighted one-hot categoricals) and reduced with PCA before "
        "k-means clustering. The number of clusters was chosen by a bootstrap "
        "stability screen (only k values whose clusters reliably re-emerge on "
        "resampling are eligible) with silhouette as the arbiter among them — "
        "silhouette alone over-splits on mixed categorical data. Usage events "
        "were aggregated to four per-customer features, log-scaled where skewed, "
        "and clustered the same way. Because the data is synthetic, we also "
        "verified recovery of the known ground-truth labels (adjusted Rand "
        "index). Association was tested with chi-square and bias-corrected "
        "Cramér's V, plus a cross-validated logistic regression predicting "
        "behavior segment from demographics.")
    add("")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output} and 3 figures to {FIGURES}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the summary report")
    parser.add_argument("--output", type=Path, default=Path("report/summary.md"))
    args = parser.parse_args()
    build_report(args.output)


if __name__ == "__main__":
    main()
