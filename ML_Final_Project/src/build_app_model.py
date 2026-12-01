"""
build_app_model.py - trains the models the web app uses and saves ONE bundle (models/app_bundle.joblib).

    python -m src.build_app_model

It uses the SAME data split, hyper-parameters and seeds as run_all.py (read from results/results.json),
the project's own NumPy trees and forest (no scikit-learn), and then CHECKS that the test metrics equal
the ones written to results.json - so the app can never silently show a different model than the report.
"""

from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    os.chdir(root)
    from src import data_prep as dp, evaluate as ev
    from src.bonuses import RandomForest
    from src.decision_tree import DecisionTree
    from src.predict import BUNDLE_PATH
else:
    from . import data_prep as dp, evaluate as ev
    from .bonuses import RandomForest
    from .decision_tree import DecisionTree
    from .predict import BUNDLE_PATH


def main() -> None:
    R = json.load(open("results/results.json", encoding="utf-8"))
    cls_cfg, reg_cfg = R["configs"]["tree_cls"], R["configs"]["tree_reg"]
    rf_cfg = R["configs"]["random_forest"]
    n_trees = rf_cfg["n_trees"]
    seed = R["seed"]

    df = dp.clean(dp.load_raw())
    X, y, names = dp.make_features(df)
    ylog = np.log(y)
    idx = np.load("results/split_indices.npz")
    tr, te = idx["train"], idx["test"]
    imp = dp.Imputer().fit(X[tr])
    Xtr, Xte = imp.transform(X[tr]), imp.transform(X[te])
    thr = R["data"]["tier_threshold_azn"]
    yt_tr, yt_te = (y[tr] > thr).astype(int), (y[te] > thr).astype(int)

    print("training the app models (own NumPy implementation) ...", flush=True)
    t_cls = DecisionTree("classification", **cls_cfg).fit(Xtr, yt_tr)
    t_reg = DecisionTree("regression", **reg_cfg).fit(Xtr, ylog[tr])
    rf_cls = RandomForest("classification", n_estimators=n_trees, max_depth=None, min_samples_leaf=rf_cfg["min_samples_leaf"],
                          random_state=seed).fit(Xtr, yt_tr)
    rf_reg = RandomForest("regression", n_estimators=n_trees, max_depth=None, min_samples_leaf=rf_cfg["min_samples_leaf"],
                          random_state=seed).fit(Xtr, ylog[tr])

    # consistency check against the numbers of the report
    f1_tree = ev.precision_recall_f1(yt_te, t_cls.predict(Xte))[2]
    f1_rf = ev.precision_recall_f1(yt_te, rf_cls.predict(Xte))[2]
    r2_tree, r2_rf = ev.r2(ylog[te], t_reg.predict(Xte)), ev.r2(ylog[te], rf_reg.predict(Xte))
    rf_key = [k for k in R["test_taskB"] if "random forest" in k][0]
    ref = {"f1_tree": R["test_taskB"]["Ours: decision tree"]["f1"], "f1_rf": R["test_taskB"][rf_key]["f1"],
           "r2_tree": R["test_taskA"]["Ours: decision tree"]["r2_log"], "r2_rf": R["test_taskA"][rf_key]["r2_log"]}
    got = {"f1_tree": f1_tree, "f1_rf": f1_rf, "r2_tree": r2_tree, "r2_rf": r2_rf}
    for k in ref:
        assert abs(ref[k] - got[k]) < 1e-9, f"{k}: bundle {got[k]:.6f} != results.json {ref[k]:.6f}"
    print("   bundle metrics == results.json:", {k: round(v, 4) for k, v in got.items()})

    # district table (train rows only) and a few real held-out listings for the demo mode
    d = df.iloc[tr]
    g = d.groupby("location").agg(n=("price", "size"), lat=("lat", "median"), lng=("lng", "median")).reset_index()
    g = g[g.n >= 20].sort_values("n", ascending=False).reset_index(drop=True)
    samples = df.iloc[te].sample(300, random_state=seed).reset_index(drop=True)
    samples["location"] = samples["location"].astype(str)
    samples["category"] = samples["category"].astype(str)
    for c in ("area_m2", "land_sot"):
        samples[c] = samples[c].astype(float)

    bundle = dict(feature_names=names, imputer_medians=imp.medians_, tier_threshold=thr, districts=g, samples=samples,
                  tree_cls=t_cls.compact(), tree_reg=t_reg.compact(), rf_cls=rf_cls.compact(), rf_reg=rf_reg.compact(),
                  built_from={"n_trees": n_trees, "seed": seed})
    os.makedirs(os.path.dirname(BUNDLE_PATH), exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    print(f"   saved {BUNDLE_PATH} ({os.path.getsize(BUNDLE_PATH) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
