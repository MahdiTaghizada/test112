"""
ablation.py - did extra features help the tree?  (validation set only; the test set is not touched)

    python -m src.ablation        # ~2 min, writes results/feature_ablation.csv

Tested on top of the final tree configurations from results.json:
  * area per room and land share of the plot (ratios a single axis-parallel split cannot form);
  * target encoding of the district name, of a 1 km and of a 400 m grid cell: the smoothed mean
    log-price of the category, computed on TRAIN only (out-of-fold for the train rows themselves,
    so a row never sees its own price).
Result recorded in the paper: none of them changes validation accuracy beyond noise, so the
plain 25 features are kept.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    os.chdir(root)
    from src import data_prep as dp, evaluate as ev
    from src.decision_tree import DecisionTree
else:
    from . import data_prep as dp, evaluate as ev
    from .decision_tree import DecisionTree


def _stats(keys, y, m):
    g = float(np.mean(y))
    s = pd.DataFrame({"k": keys, "y": y}).groupby("k")["y"].agg(["sum", "count"])
    return ((s["sum"] + m * g) / (s["count"] + m)).to_dict(), g


def target_encode(keys_tr, y_tr, keys_other, m=10.0, folds=5, seed=42):
    """Smoothed mean of y per key. Train rows: out-of-fold. Other rows: fitted on the whole train."""
    fold = np.random.default_rng(seed).permutation(len(keys_tr)) % folds
    enc_tr = np.empty(len(keys_tr))
    for f in range(folds):
        fit, app = fold != f, fold == f
        enc, g = _stats(keys_tr[fit], y_tr[fit], m)
        enc_tr[app] = [enc.get(k, g) for k in keys_tr[app]]
    enc, g = _stats(keys_tr, y_tr, m)
    return enc_tr, [np.array([enc.get(k, g) for k in ko]) for ko in keys_other]


def main() -> None:
    R = json.load(open("results/results.json", encoding="utf-8"))
    cls_cfg, reg_cfg = R["configs"]["tree_cls"], R["configs"]["tree_reg"]
    df = dp.clean(dp.load_raw())
    X, y, names = dp.make_features(df)
    ylog = np.log(y)
    idx = np.load("results/split_indices.npz")
    tr, va = idx["train"], idx["val"]
    Xtr, Xva = dp.impute(X[tr], X[va])
    thr = R["data"]["tier_threshold_azn"]
    yt_tr, yt_va = (y[tr] > thr).astype(int), (y[va] > thr).astype(int)
    a, r, land = (names.index(n) for n in ("area_m2", "rooms", "land_sot"))

    loc = df["location"].astype(str).to_numpy()
    cell = lambda w: np.array([f"{round(la / w)}_{round(ln / w)}" for la, ln in zip(df["lat"], df["lng"])])
    variants = {"25 xüsusiyyət (əsas)": (Xtr, Xva)}
    ratio = lambda M: np.column_stack([M, M[:, a] / np.maximum(M[:, r], 1), M[:, land] * 100 / M[:, a]])
    variants["+ sahə/otaq, torpaq/sahə nisbəti"] = (ratio(Xtr), ratio(Xva))
    for label, keys in [("+ rayon üzrə orta log-qiymət", loc), ("+ 1 km şəbəkə üzrə orta log-qiymət", cell(0.01)),
                        ("+ 400 m şəbəkə üzrə orta log-qiymət", cell(0.004))]:
        e_tr, (e_va,) = target_encode(keys[tr], ylog[tr], [keys[va]])
        variants[label] = (np.column_stack([Xtr, e_tr]), np.column_stack([Xva, e_va]))

    rows = []
    for label, (A, B) in variants.items():
        reg = DecisionTree("regression", **reg_cfg).fit(A, ylog[tr])
        cls = DecisionTree("classification", **cls_cfg).fit(A, yt_tr)
        rows.append({"variant": label, "n_features": A.shape[1], "val_rmse_log": ev.rmse(ylog[va], reg.predict(B)),
                     "val_r2_log": ev.r2(ylog[va], reg.predict(B)),
                     "val_f1": ev.precision_recall_f1(yt_va, cls.predict(B))[2]})
        print("  ", rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/feature_ablation.csv", index=False)


if __name__ == "__main__":
    main()
