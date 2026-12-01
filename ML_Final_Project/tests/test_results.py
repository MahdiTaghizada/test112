"""Consistency of saved results, tables and figures (no recomputation)."""
import json
import os
import unittest

import pandas as pd

R_PATH = "results/results.json"


def _need():
    if not os.path.exists(R_PATH):
        raise unittest.SkipTest("results/results.json missing (run python -m src.run_all)")
    return json.load(open(R_PATH, encoding="utf-8"))


def test_results_are_complete_and_sane():
    R = _need()
    for k in ("data", "configs", "test_taskA", "test_taskB", "cv_taskA", "cv_taskB", "pruning", "random_forest", "agreement"):
        assert k in R, k
    A, B = R["test_taskA"], R["test_taskB"]
    rf = [k for k in B if "random forest" in k][0]
    assert B[rf]["f1"] > B["Ours: decision tree"]["f1"] > B["Ours: Pegasos linear SVM"]["f1"]     # forest > tree > linear SVM
    assert A[rf]["r2_log"] > A["Ours: decision tree"]["r2_log"] > A["Ours: Ridge regression"]["r2_log"]
    assert abs(B["Ours: decision tree"]["f1"] - B["sklearn DecisionTreeClassifier"]["f1"]) < 0.01     # our tree ~ sklearn
    assert R["agreement"]["cls_pred_agreement"] > 0.97      # 0.9986 for the final depth-12 tree; unlimited-depth trees differ on ties (~0.98)
    assert abs(R["data"]["premium_share"]["test"] - 0.5) < 0.02                                       # median split is balanced
    assert A["Baseline: train-mean log price"]["r2_log"] < 1e-6                                       # sanity: constant model has R2 = 0
    assert R["random_forest"]["test_rmse_log"][-1] < R["random_forest"]["test_rmse_log"][0]           # more trees help


def test_every_registered_figure_exists_with_a_note():
    _need()
    from src import plots
    notes_path = "report/figures/figure_notes.json"
    if not os.path.exists(notes_path):
        raise unittest.SkipTest("figures not generated")
    notes = json.load(open(notes_path, encoding="utf-8"))
    assert set(notes) == set(plots.REGISTRY)
    for fid, n in notes.items():
        assert os.path.exists(f"report/figures/{fid}.png") and os.path.exists(f"report/figures/{fid}.pdf"), fid
        assert len(n["note"]) > 80 and "nan" not in n["note"].lower().split(), fid


def test_csv_tables_match_json():
    R = _need()
    T = pd.read_csv("results/test_results_taskB.csv", index_col=0)
    for name, m in R["test_taskB"].items():
        assert abs(T.loc[name, "f1"] - m["f1"]) < 1e-9
