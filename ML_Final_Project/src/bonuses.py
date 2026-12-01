"""
bonuses.py - Optional bonus implementations (Problems 8, 9, 10).

Implemented FROM SCRATCH in NumPy:
  * Problem 8: Linear / Ridge regression via the normal equations
        w_hat = (X^T X + lambda * I)^(-1) X^T y
    as a Task A baseline, compared against DecisionTree and sklearn Ridge.
  * Problem 9: Ensembles from our own DecisionTree:
        RandomForestRegressor and RandomForestClassifier
    with bootstrap aggregation (bagging) and random feature subsampling.
  * Problem 10: Unsupervised & geospatial EDA:
        PCA (SVD-based) and K-Means clustering on coordinates (lat, lng)
    to discover geographic market segments and sharpen residual error analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.decision_tree import DecisionTree
from src import evaluate as ev


# ============================================================================
# Problem 8: From-Scratch Ridge Regression (Normal Equations)
# ============================================================================
class RidgeRegression:
    """
    Linear Ridge Regression solved via normal equations:
        w_hat = (X_c^T X_c + lambda * I)^(-1) X_c^T y_c
    where X_c and y_c are centered by subtracting column means.
    """
    def __init__(self, lambda_: float = 1.0, fit_intercept: bool = True):
        self.lambda_ = float(lambda_)
        self.fit_intercept = fit_intercept
        self.coef_ = None
        self.intercept_ = 0.0
        self.x_mean_ = None
        self.y_mean_ = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeRegression:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape

        if self.fit_intercept:
            self.x_mean_ = X.mean(axis=0)
            self.y_mean_ = float(y.mean())
            Xc = X - self.x_mean_
            yc = y - self.y_mean_
            A = Xc.T @ Xc + self.lambda_ * np.eye(d)
            self.coef_ = np.linalg.solve(A, Xc.T @ yc)
            self.intercept_ = self.y_mean_ - float(self.x_mean_ @ self.coef_)
        else:
            A = X.T @ X + self.lambda_ * np.eye(d)
            self.coef_ = np.linalg.solve(A, X.T @ y)
            self.intercept_ = 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return X @ self.coef_ + self.intercept_


# ============================================================================
# Problem 9: From-Scratch Random Forest Ensemble from Own Decision Trees
# ============================================================================
class RandomForest:
    """
    Random Forest (Breiman 2001) built from our own NumPy DecisionTree.

      * every tree is grown on a bootstrap sample (rows drawn with replacement);
      * at EVERY node a fresh random subset of `max_features` features is searched
        (sqrt(d) for classification, d/3 for regression by default) - this per-node
        sampling is what decorrelates the trees.  (Choosing one feature subset per
        TREE is only the "random subspace" method and is clearly weaker.)
      * regression: mean of the tree predictions; classification: soft vote, i.e. the
        mean of the leaf class frequencies (hard majority voting is available via
        `predict`'s thresholding of the same probability);
      * out-of-bag (OOB) predictions - each row is predicted only by the trees that
        did not see it - give a free, honest generalisation estimate (`oob_pred_`).
    """

    def __init__(
        self,
        task: str = "regression",
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 3,
        max_features: str | int | float | None = "auto",
        bootstrap: bool = True,
        oob: bool = False,
        random_state: int = 42,
    ):
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self.task = task
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob = oob
        self.random_state = random_state
        self.estimators_: list[DecisionTree] = []

    def _tree_max_features(self):
        if self.max_features == "auto":
            return "sqrt" if self.task == "classification" else "third"
        return self.max_features

    def _tree_output(self, tree: DecisionTree, X: np.ndarray) -> np.ndarray:
        """One tree's contribution: P(class 1) for classification, the prediction for regression."""
        if self.task == "classification":
            proba = tree.predict_proba(X)
            return proba[:, 1] if proba.shape[1] > 1 else np.full(len(X), float(tree.classes_[0]))
        return tree.predict(X)

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForest:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        crit = "mse" if self.task == "regression" else "gini"
        self.estimators_ = []
        oob_sum = np.zeros(n)
        oob_cnt = np.zeros(n)
        importances = np.zeros(X.shape[1])

        for _ in range(self.n_estimators):
            rows = rng.integers(0, n, n) if self.bootstrap else np.arange(n)
            tree = DecisionTree(task=self.task, criterion=crit, max_depth=self.max_depth,
                                min_samples_leaf=self.min_samples_leaf,
                                max_features=self._tree_max_features(),
                                random_state=int(rng.integers(0, 2**31 - 1)))
            tree.fit(X[rows], y[rows])
            self.estimators_.append(tree)
            importances += tree.feature_importances_
            if self.oob and self.bootstrap:
                out_of_bag = np.setdiff1d(np.arange(n), rows, assume_unique=False)
                if len(out_of_bag):
                    oob_sum[out_of_bag] += self._tree_output(tree, X[out_of_bag])
                    oob_cnt[out_of_bag] += 1

        self.feature_importances_ = importances / max(importances.sum(), 1e-300)
        if self.oob and self.bootstrap:
            seen = oob_cnt > 0
            self.oob_pred_ = np.where(seen, oob_sum / np.maximum(oob_cnt, 1), np.nan)
            self.oob_coverage_ = float(seen.mean())
        return self

    def compact(self) -> RandomForest:
        """Shrink every tree to flat arrays (for saving); predictions are unchanged."""
        for t in self.estimators_:
            t.compact()
        self.oob_pred_ = None
        return self

    def _mean_output(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.mean([self._tree_output(t, X) for t in self.estimators_], axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = self._mean_output(X)
        return out if self.task == "regression" else (out >= 0.5).astype(int)

    def staged_output(self, X: np.ndarray, ns) -> dict:
        """{B: mean output of the FIRST B trees} - one fit gives the whole 'error vs #trees' curve."""
        X = np.asarray(X, dtype=float)
        outs = np.cumsum([self._tree_output(t, X) for t in self.estimators_], axis=0)
        return {int(b): outs[b - 1] / b for b in ns if 1 <= b <= len(self.estimators_)}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Classification only: [P(class 0), P(class 1)] (mean of the leaf frequencies)."""
        if self.task != "classification":
            raise AttributeError("predict_proba is only defined for classification")
        p1 = self._mean_output(X)
        return np.column_stack([1.0 - p1, p1])


# ============================================================================
# Problem 10: Unsupervised & Geospatial EDA (PCA & K-Means on Lat/Lng)
# ============================================================================
class PCA:
    """
    Principal Component Analysis (PCA) via SVD:
        X_c = U * S * V^T
    """
    def __init__(self, n_components: int = 2):
        self.n_components = n_components
        self.components_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None

    def fit(self, X: np.ndarray) -> PCA:
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        n = X.shape[0]

        # SVD on centered matrix
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:self.n_components]
        var = (S ** 2) / (n - 1)
        self.explained_variance_ratio_ = var[:self.n_components] / var.sum()
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class KMeans:
    """
    K-Means clustering in pure NumPy with random initialization.
    """
    def __init__(self, n_clusters: int = 5, max_iter: int = 100, random_state: int = 42):
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self.cluster_centers_ = None

    def fit(self, X: np.ndarray) -> KMeans:
        X = np.asarray(X, dtype=float)
        rng = np.random.RandomState(self.random_state)
        n = X.shape[0]

        # Random sample initialization
        init_idx = rng.choice(n, size=self.n_clusters, replace=False)
        self.cluster_centers_ = X[init_idx].copy()

        for _ in range(self.max_iter):
            # Euclidean distance to each centroid
            dists = np.linalg.norm(X[:, None, :] - self.cluster_centers_[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)

            new_centers = np.zeros_like(self.cluster_centers_)
            for k in range(self.n_clusters):
                mask = (labels == k)
                if np.any(mask):
                    new_centers[k] = X[mask].mean(axis=0)
                else:
                    new_centers[k] = self.cluster_centers_[k]

            if np.allclose(self.cluster_centers_, new_centers, atol=1e-5):
                break
            self.cluster_centers_ = new_centers

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        dists = np.linalg.norm(X[:, None, :] - self.cluster_centers_[None, :, :], axis=2)
        return np.argmin(dists, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).predict(X)
