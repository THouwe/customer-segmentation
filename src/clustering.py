"""Reusable clustering, k-selection, and validation.

Validation goes beyond silhouette in two ways:

- bootstrap stability: refit on repeated 80% subsamples and measure ARI
  against the full-data labels (restricted to the subsample). Unstable
  clusters -> low ARI -> the segmentation is an artifact of the sample.
- ground-truth recovery: since the data is synthetic, we can score ARI
  against the hidden ``_true_*`` labels to confirm the pipeline actually
  recovers the embedded structure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from src.features import aggregate_usage, encode_demographics, scale_usage


def fit_model(X: np.ndarray, k: int, method: str, seed: int = 42) -> np.ndarray:
    """Fit one clustering model and return labels."""
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    if method == "gmm":
        return GaussianMixture(n_components=k, n_init=5, random_state=seed).fit_predict(X)
    if method == "hierarchical":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    raise ValueError(f"unknown method: {method}")


def select_k(
    X: np.ndarray,
    k_range: range,
    method: str = "kmeans",
    seed: int = 42,
    n_boot: int = 15,
    stability_tol: float = 0.02,
    silhouette_tol: float = 0.01,
) -> tuple[int, pd.DataFrame]:
    """Sweep k and score each candidate on silhouette AND bootstrap stability.

    Silhouette alone is a poor selector on FAMD-encoded mixed data: adding
    clusters that cut along single categorical variables keeps nudging it up,
    so it tends to over-split. We therefore use stability as a screen and
    silhouette as the arbiter: keep the candidates whose bootstrap stability
    is within ``stability_tol`` of the best observed stability, then pick the
    highest-silhouette k among them. Silhouette differences below
    ``silhouette_tol`` are treated as ties, resolved toward the larger k
    (finer segmentation at no measured quality cost). For GMM, BIC is also
    reported (lower is better) as a secondary check the notebook can discuss.
    """
    records = []
    for k in k_range:
        labels = fit_model(X, k, method, seed)
        stab = bootstrap_stability(X, k, method, n_boot=n_boot, seed=seed)
        rec = {
            "k": k,
            "silhouette": silhouette_score(X, labels),
            "stability_ari": stab["mean_ari"],
        }
        if method == "gmm":
            gm = GaussianMixture(n_components=k, n_init=5, random_state=seed).fit(X)
            rec["bic"] = gm.bic(X)
        records.append(rec)
    scores = pd.DataFrame(records)
    stable = scores[scores["stability_ari"] >= scores["stability_ari"].max() - stability_tol]
    tied = stable[stable["silhouette"] >= stable["silhouette"].max() - silhouette_tol]
    best_k = int(tied["k"].max())
    return best_k, scores


def bootstrap_stability(
    X: np.ndarray,
    k: int,
    method: str = "kmeans",
    n_boot: int = 30,
    frac: float = 0.8,
    seed: int = 42,
) -> dict:
    """Refit on subsamples; ARI of subsample labels vs. full-data labels.

    ARI ≈ 1 means the same partition keeps re-emerging; below ~0.6 the
    clusters should not be trusted as stable segments.
    """
    rng = np.random.default_rng(seed)
    full_labels = fit_model(X, k, method, seed)
    n = X.shape[0]
    aris = []
    for b in range(n_boot):
        idx = rng.choice(n, size=int(frac * n), replace=False)
        sub_labels = fit_model(X[idx], k, method, seed + b + 1)
        aris.append(adjusted_rand_score(full_labels[idx], sub_labels))
    aris = np.asarray(aris)
    return {
        "mean_ari": float(aris.mean()),
        "std_ari": float(aris.std()),
        "min_ari": float(aris.min()),
        "n_boot": n_boot,
    }


def recovery_score(labels: np.ndarray, true_labels: pd.Series) -> float:
    """ARI between recovered clusters and the hidden ground-truth labels."""
    return float(adjusted_rand_score(true_labels, labels))


# ---------------------------------------------------------------------------
# Phase runners (used by both the CLI and the notebooks)
# ---------------------------------------------------------------------------

def run_demographic_phase(
    input_path: Path,
    k_range: range,
    method: str = "kmeans",
    n_components: int = 5,
    seed: int = 42,
) -> dict:
    """Full Phase 1: encode -> FAMD/PCA -> select k -> cluster -> validate."""
    df = pd.read_csv(input_path)
    X_enc, feat_names = encode_demographics(df)
    pca = PCA(n_components=n_components, random_state=seed)
    X = pca.fit_transform(X_enc)

    best_k, scores = select_k(X, k_range, method, seed)
    labels = fit_model(X, best_k, method, seed)
    stability = bootstrap_stability(X, best_k, method, seed=seed)

    result = {
        "df": df.assign(cluster_label=labels),
        "X": X,
        "pca": pca,
        "feature_names": feat_names,
        "best_k": best_k,
        "k_scores": scores,
        "stability": stability,
        "explained_variance": pca.explained_variance_ratio_.tolist(),
    }
    if "_true_persona" in df.columns:
        result["recovery_ari"] = recovery_score(labels, df["_true_persona"])
    return result


def run_behavioral_phase(
    input_path: Path,
    k_range: range,
    method: str = "kmeans",
    seed: int = 42,
) -> dict:
    """Full Phase 2: aggregate events -> scale -> select k -> cluster -> validate."""
    events = pd.read_csv(input_path)
    usage = aggregate_usage(events)
    X, feat_names = scale_usage(usage)

    best_k, scores = select_k(X, k_range, method, seed)
    labels = fit_model(X, best_k, method, seed)
    stability = bootstrap_stability(X, best_k, method, seed=seed)

    result = {
        "df": usage.assign(behavior_label=labels),
        "X": X,
        "feature_names": feat_names,
        "best_k": best_k,
        "k_scores": scores,
        "stability": stability,
    }
    if "_true_behavior_segment" in usage.columns:
        result["recovery_ari"] = recovery_score(labels, usage["_true_behavior_segment"])
    return result


def _write_outputs(result: dict, output: Path, phase: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    result["df"].to_csv(output, index=False)
    metrics = {
        "phase": phase,
        "best_k": result["best_k"],
        "k_scores": result["k_scores"].to_dict(orient="records"),
        "stability": result["stability"],
        "recovery_ari": result.get("recovery_ari"),
    }
    if "explained_variance" in result:
        metrics["explained_variance"] = result["explained_variance"]
    metrics_path = output.with_name(output.stem + "_metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Wrote {output} and {metrics_path}")
    print(f"best_k={result['best_k']}  "
          f"stability mean ARI={result['stability']['mean_ari']:.3f}  "
          f"recovery ARI={result.get('recovery_ari', float('nan')):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one clustering phase")
    parser.add_argument("--phase", choices=["demographic", "behavioral"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--k-range", type=int, nargs=2, default=[3, 8], metavar=("MIN", "MAX"))
    parser.add_argument("--method", choices=["kmeans", "gmm", "hierarchical"], default="kmeans")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    k_range = range(args.k_range[0], args.k_range[1] + 1)
    if args.phase == "demographic":
        result = run_demographic_phase(args.input, k_range, args.method, seed=args.seed)
    else:
        result = run_behavioral_phase(args.input, k_range, args.method, seed=args.seed)
    _write_outputs(result, args.output, args.phase)


if __name__ == "__main__":
    main()
