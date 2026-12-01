"""Inference module: same feature path as training, sane outputs, input checks."""
import os
import unittest

import numpy as np

from src.predict import BUNDLE_PATH, Predictor


def _need_bundle():
    if not os.path.exists(BUNDLE_PATH):
        raise unittest.SkipTest("models/app_bundle.joblib missing (run python -m src.build_app_model)")


def _frame(P, s):
    return P.frame(area_m2=s["area_m2"], rooms=s["rooms"], floor=s["floor"], total_floors=s["total_floors"],
                   land_sot=s["land_sot"] if s["land_sot"] == s["land_sot"] else 0.0, lat=s["lat"], lng=s["lng"],
                   category=s["category"], district=s["location"], repaired=s["repaired"], has_mortgage=s["has_mortgage"],
                   has_bill_of_sale=s["has_bill_of_sale"], is_owner=s["is_owner"])


def test_predictions_on_held_out_listings_are_reasonable():
    _need_bundle()
    P = Predictor.load()
    errs_t, errs_f, tiers = [], [], []
    for i in range(120):
        s = P.sample_listing(i)
        f = _frame(P, s)
        t, r = P.predict(f, "tree"), P.predict(f, "forest")
        assert t.price > 0 and r.price > 0 and 0 <= t.p_premium <= 1 and 0 <= r.p_premium <= 1
        assert r.low <= r.price * 1.0001 and r.high >= r.price * 0.9999 or r.low <= r.high
        errs_t.append(abs(t.price - s["price"]) / s["price"])
        errs_f.append(abs(r.price - s["price"]) / s["price"])
        tiers.append(int(r.tier == int(s["price"] > P.threshold)))
    assert np.median(errs_t) < 0.2 and np.median(errs_f) < 0.2          # report: median APE ~ 11%
    assert np.mean(tiers) > 0.85                                          # report: ~94% accuracy


def test_feature_vector_matches_training_pipeline():
    _need_bundle()
    from src import data_prep as dp
    P = Predictor.load()
    s = P.sample_listing(3)
    f = _frame(P, s)
    x = P.vector(f)
    X, _, names = dp.make_features(f)
    assert names == P.names and x.shape == (1, len(names)) and not np.isnan(x).any()
    keep = ~np.isnan(X[0])
    assert np.allclose(x[0, keep], X[0, keep])                            # only NaNs were filled


def test_decision_path_and_warnings():
    _need_bundle()
    P = Predictor.load()
    f = P.frame(area_m2=80, rooms=3, floor=4, total_floors=9, lat=40.39, lng=49.85, category="new_build")
    pr = P.predict(f, "tree")
    assert pr.steps and pr.steps[-1]["question"] == "Yarpaq" and not pr.warnings
    w = P.predict(P.frame(area_m2=5000, lat=41.6, lng=48.0, category="old_stock"), "tree").warnings
    assert len(w) == 2
    house = P.frame(area_m2=200, lat=40.45, lng=49.9, category="house_villa", land_sot=6, floor=3, total_floors=3)
    assert np.isnan(house.loc[0, "floor"])                                # houses carry no floor information
    try:
        P.frame(area_m2=50, lat=40.4, lng=49.8, category="castle")
        raise AssertionError("bad category accepted")
    except ValueError:
        pass


def test_bigger_flat_costs_more():
    _need_bundle()
    P = Predictor.load()
    prices = [P.predict(P.frame(area_m2=a, rooms=3, floor=4, total_floors=9, lat=40.39, lng=49.85, category="new_build"), "forest").price
              for a in (40, 80, 160)]
    assert prices[0] < prices[1] < prices[2]
