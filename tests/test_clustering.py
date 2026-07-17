import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from src.clustering import bootstrap_stability, fit_model, recovery_score, select_k


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(n_samples=300, centers=4, cluster_std=0.8, random_state=0)
    return X, y


def test_select_k_finds_true_k_on_separated_blobs(blobs):
    X, _ = blobs
    best_k, scores = select_k(X, range(2, 7), method="kmeans")
    assert best_k == 4
    assert set(scores["k"]) == {2, 3, 4, 5, 6}
    assert scores["silhouette"].between(-1, 1).all()


def test_select_k_gmm_reports_bic(blobs):
    X, _ = blobs
    _, scores = select_k(X, range(3, 5), method="gmm")
    assert "bic" in scores.columns


def test_fit_model_all_methods(blobs):
    X, _ = blobs
    for method in ["kmeans", "gmm", "hierarchical"]:
        labels = fit_model(X, 4, method)
        assert len(labels) == len(X)
        assert len(np.unique(labels)) == 4


def test_fit_model_unknown_method_raises(blobs):
    X, _ = blobs
    with pytest.raises(ValueError):
        fit_model(X, 3, "dbscan")


def test_bootstrap_stability_high_on_separated_blobs(blobs):
    X, _ = blobs
    result = bootstrap_stability(X, 4, method="kmeans", n_boot=10)
    assert result["mean_ari"] > 0.9
    assert 0 <= result["min_ari"] <= 1


def test_bootstrap_stability_low_on_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))  # no cluster structure at all
    result = bootstrap_stability(X, 4, method="kmeans", n_boot=10)
    assert result["mean_ari"] < 0.6


def test_recovery_score_perfect_and_random(blobs):
    X, y = blobs
    labels = fit_model(X, 4, "kmeans")
    assert recovery_score(labels, pd.Series(y)) > 0.9
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(y)
    assert abs(recovery_score(shuffled, pd.Series(y))) < 0.1
