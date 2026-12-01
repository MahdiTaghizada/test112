"""Tests for the tree extensions: cost-complexity pruning, per-node feature sampling, compact(), decision_path, forest."""
import copy

import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.bonuses import RandomForest
from src.decision_tree import DecisionTree


def _reg_data(n=1500, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 6))
    y = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.4 * X[:, 3] + r.normal(0, 0.3, n)
    return X, y


def test_pruning_matches_sklearn_ccp_alpha():
    X, y = _reg_data()
    full = DecisionTree("regression", "mse", min_samples_leaf=2).fit(X, y)
    for alpha in [1e-4, 1e-3, 5e-3, 2e-2]:
        mine = full.pruned(alpha)
        sk = DecisionTreeRegressor(min_samples_leaf=2, ccp_alpha=alpha, random_state=0).fit(X, y)
        assert abs(mine.get_n_leaves() - sk.get_n_leaves()) <= max(2, 0.02 * sk.get_n_leaves()), (alpha, mine.get_n_leaves(), sk.get_n_leaves())
    yc = (y > np.median(y)).astype(int)
    fullc = DecisionTree("classification", "gini", min_samples_leaf=2).fit(X, yc)
    for alpha in [1e-3, 5e-3]:
        mine = fullc.pruned(alpha)
        sk = DecisionTreeClassifier(min_samples_leaf=2, ccp_alpha=alpha, random_state=0).fit(X, yc)
        assert abs(mine.get_n_leaves() - sk.get_n_leaves()) <= max(2, 0.03 * sk.get_n_leaves())


def test_pruning_properties():
    X, y = _reg_data()
    full = DecisionTree("regression", "mse").fit(X, y)
    before = copy.deepcopy(full.predict(X))
    sizes = [full.pruned(a).get_n_leaves() for a in [0, 1e-4, 1e-3, 1e-2, 1e-1, 10.0]]
    assert sizes == sorted(sizes, reverse=True) and sizes[-1] == 1          # monotone, ends in the root
    assert np.array_equal(full.predict(X), before)                           # pruned() does not touch the original
    a = DecisionTree("regression", "mse", ccp_alpha=1e-3).fit(X, y)
    assert a.get_n_leaves() == full.pruned(1e-3).get_n_leaves()              # fit(ccp_alpha) == fit then prune
    assert abs(a.feature_importances_.sum() - 1) < 1e-9


def test_default_tree_unchanged_by_extensions():
    """max_features=None, ccp_alpha=0 must reproduce the plain CART (same predictions as sklearn on tie-free data)."""
    X, y = _reg_data(800)
    mine = DecisionTree("regression", "mse", max_depth=6, min_samples_leaf=5).fit(X, y)
    sk = DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=0).fit(X, y)
    assert np.mean(np.abs(mine.predict(X) - sk.predict(X)) < 1e-9) > 0.99


def test_max_features_is_random_but_reproducible():
    X, y = _reg_data()
    kw = dict(task="regression", criterion="mse", max_depth=8, max_features=2)
    a = DecisionTree(random_state=1, **kw).fit(X, y)
    b = DecisionTree(random_state=1, **kw).fit(X, y)
    c = DecisionTree(random_state=2, **kw).fit(X, y)
    assert np.array_equal(a.predict(X), b.predict(X))
    assert not np.array_equal(a.predict(X), c.predict(X))
    assert DecisionTree(max_features="sqrt")._n_candidate_features(25) == 5
    assert DecisionTree(max_features="third")._n_candidate_features(25) == 8
    assert DecisionTree(max_features=0.2)._n_candidate_features(10) == 2


def test_forest_beats_single_tree_and_oob_is_honest():
    X, y = _reg_data(2400)
    Xtr, ytr, Xte, yte = X[:1600], y[:1600], X[1600:], y[1600:]
    tree = DecisionTree("regression", "mse", min_samples_leaf=3).fit(Xtr, ytr)
    rf = RandomForest("regression", n_estimators=40, min_samples_leaf=3, oob=True, random_state=0).fit(Xtr, ytr)
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    e_tree, e_rf = rmse(yte, tree.predict(Xte)), rmse(yte, rf.predict(Xte))
    assert e_rf < 0.85 * e_tree, (e_rf, e_tree)           # a real forest must clearly beat one deep tree
    ok = ~np.isnan(rf.oob_pred_)
    assert rf.oob_coverage_ > 0.99
    assert abs(rmse(ytr[ok], rf.oob_pred_[ok]) - e_rf) < 0.12   # OOB error approximates the test error
    st = rf.staged_output(Xte, [1, 10, 40])
    assert np.allclose(st[40], rf.predict(Xte))
    assert rmse(yte, st[10]) < rmse(yte, st[1])


def test_forest_classification_probabilities():
    X, y = _reg_data(1800)
    yc = (y > np.median(y)).astype(int)
    rf = RandomForest("classification", n_estimators=25, min_samples_leaf=3, random_state=0).fit(X[:1200], yc[:1200])
    P = rf.predict_proba(X[1200:])
    assert P.shape == (600, 2) and np.allclose(P.sum(1), 1) and ((P >= 0) & (P <= 1)).all()
    assert np.array_equal(rf.predict(X[1200:]), (P[:, 1] >= 0.5).astype(int))
    assert np.mean(rf.predict(X[1200:]) == yc[1200:]) > 0.8


def test_compact_keeps_predictions_and_decision_path():
    X, y = _reg_data()
    yc = (y > np.median(y)).astype(int)
    t = DecisionTree("classification", "gini", max_depth=7).fit(X, yc)
    p_before, proba_before = t.predict(X), t.predict_proba(X)
    path = t.decision_path(X[0])
    t.compact()
    assert t.root is None and np.array_equal(t.predict(X), p_before) and np.allclose(t.predict_proba(X), proba_before, atol=1e-6)
    assert t.decision_path(X[0]) == path
    # the path really ends in the leaf that predict() uses
    assert path[-1][0] == t.apply(X[:1])[0] and all(s[3] == (X[0, s[1]] <= s[2]) for s in path[:-1])
