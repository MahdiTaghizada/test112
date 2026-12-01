"""
predict.py - turns a few human-friendly inputs into a price estimate and a tier decision.

No Streamlit here, so it can be unit-tested and reused from a notebook or a script.
It re-uses `data_prep.make_features`, i.e. EXACTLY the feature engineering of the training
pipeline, followed by the train-fitted median imputer stored in the model bundle.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src import data_prep as dp
    from src.labels import FEATURE_AZ
else:
    from . import data_prep as dp
    from .labels import FEATURE_AZ

BUNDLE_PATH = "models/app_bundle.joblib"
CATEGORIES = ("new_build", "old_stock", "house_villa")
LIMITS = {"area_m2": dp.AREA_RANGE, "rooms": (1, dp.ROOMS_MAX), "land_sot": (0.0, 500.0)}
BAKU_BOX = (40.25, 40.55, 49.6, 50.2)          # lat_min, lat_max, lng_min, lng_max (where most listings are)
YESNO = {"Bəli": 1.0, "Xeyr": 0.0, "Bilmirəm": np.nan}


@dataclass
class Prediction:
    price: float                       # point estimate, AZN
    low: float                         # 10th percentile of the individual trees (forest) or None
    high: float
    p_premium: float                   # probability of the premium tier
    tier: int                          # 1 = premium
    model: str
    steps: list = field(default_factory=list)      # decision path (tree model only)
    warnings: list = field(default_factory=list)


class Predictor:
    def __init__(self, bundle: dict):
        self.b = bundle
        self.names = bundle["feature_names"]
        self.threshold = bundle["tier_threshold"]
        self.districts: pd.DataFrame = bundle["districts"]

    @classmethod
    def load(cls, path: str = BUNDLE_PATH) -> "Predictor":
        return cls(joblib.load(path))

    # ---- input -> one-row cleaned frame -> feature vector ----------------------
    def frame(self, *, area_m2, rooms=np.nan, floor=np.nan, total_floors=np.nan, land_sot=0.0, lat, lng,
              category="new_build", district="", repaired=np.nan, has_mortgage=np.nan,
              has_bill_of_sale=np.nan, is_owner=np.nan) -> pd.DataFrame:
        if category not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}")
        if category == "house_villa":                 # houses have no floor information in the data
            floor = total_floors = np.nan
        elif land_sot in (None, np.nan):
            land_sot = 0.0
        return pd.DataFrame([{
            "price": 1.0, "area_m2": float(area_m2), "rooms": float(rooms), "floor": float(floor),
            "total_floors": float(total_floors), "land_sot": float(land_sot or 0.0), "lat": float(lat), "lng": float(lng),
            "location": district or "", "category": category, "repaired": repaired, "has_mortgage": has_mortgage,
            "has_bill_of_sale": has_bill_of_sale, "is_owner": is_owner}])

    def vector(self, frame: pd.DataFrame) -> np.ndarray:
        X, _, names = dp.make_features(frame)
        assert names == self.names, "feature order differs from the trained model"
        med = self.b["imputer_medians"]
        r, c = np.where(np.isnan(X))
        X[r, c] = med[c]
        return X

    def check(self, f: pd.DataFrame) -> list:
        """Human-readable warnings about inputs outside the range the model was trained on."""
        w, r = [], f.iloc[0]
        lo, hi = LIMITS["area_m2"]
        if not lo <= r.area_m2 <= hi:
            w.append(f"Sahə təlim diapazonundan ({lo:.0f}–{hi:.0f} m²) kənardır: proqnoz etibarsız ola bilər.")
        if not (BAKU_BOX[0] <= r.lat <= BAKU_BOX[1] and BAKU_BOX[2] <= r.lng <= BAKU_BOX[3]):
            w.append("Koordinatlar Bakı və Abşeron ərazisindən kənardır: model əsasən bu ərazidəki elanlarla öyrədilib.")
        if r.floor == r.floor and r.total_floors == r.total_floors and r.floor > r.total_floors:
            w.append("Mərtəbə binanın mərtəbə sayından böyükdür.")
        return w

    # ---- prediction ------------------------------------------------------------
    def predict(self, frame: pd.DataFrame, model: str = "tree") -> Prediction:
        x = self.vector(frame)
        warn = self.check(frame)
        if model == "tree":
            reg, cls = self.b["tree_reg"], self.b["tree_cls"]
            price = float(np.exp(reg.predict(x)[0]))
            p1 = float(cls.predict_proba(x)[0, 1])
            steps = self.explain(cls, x[0])
            return Prediction(price, None, None, p1, int(p1 >= 0.5), model, steps, warn)
        if model == "forest":
            reg, cls = self.b["rf_reg"], self.b["rf_cls"]
            per_tree = np.array([t.predict(x)[0] for t in reg.estimators_])
            price = float(np.exp(per_tree.mean()))
            lo, hi = np.exp(np.quantile(per_tree, [0.1, 0.9]))
            p1 = float(cls.predict_proba(x)[0, 1])
            return Prediction(price, float(lo), float(hi), p1, int(p1 >= 0.5), model, [], warn)
        raise ValueError("model must be 'tree' or 'forest'")

    # ---- why? -------------------------------------------------------------------
    def explain(self, tree, x: np.ndarray) -> list:
        """The sequence of questions the classification tree asked about this listing."""
        out = []
        for _, f, thr, went_left, n in tree.decision_path(x)[:-1]:
            name = FEATURE_AZ.get(self.names[f], self.names[f])
            val = x[f]
            binary = abs(thr - 0.5) < 1e-9
            if binary:
                q = f"{name}?"
                ans = "xeyr" if went_left else "bəli"
            else:
                fmt = ".4f" if self.names[f] in ("lat", "lng") else ",.4g"
                q = f"{name}: {val:{fmt}} ≤ {thr:{fmt}}?".replace(",", " ")
                ans = "hə" if went_left else "yox"
            out.append({"question": q, "answer": ans, "samples": n})
        leaf = tree.decision_path(x)[-1]
        out.append({"question": "Yarpaq", "answer": f"{leaf[4]:,} oxşar təlim elanı".replace(",", " "), "samples": leaf[4]})
        return out

    # ---- helpers for the UI ------------------------------------------------------
    def district_names(self) -> list:
        return self.districts["location"].tolist()

    def district_coords(self, name: str):
        r = self.districts[self.districts["location"] == name]
        return (float(r.iloc[0]["lat"]), float(r.iloc[0]["lng"])) if len(r) else None

    def sample_listing(self, i: int) -> dict:
        return self.b["samples"].iloc[i % len(self.b["samples"])].to_dict()
