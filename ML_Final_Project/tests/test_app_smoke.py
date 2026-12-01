"""
Smoke test of app.py WITHOUT Streamlit: a recording fake `streamlit` module runs the whole script
(every tab, both models, every figure group, house and flat) and fails on any exception or st.error.
This does not check how the page looks - only that the code path works.
"""
import os
import runpy
import sys
import types
import unittest


class FakeSt:
    def __init__(self, overrides=None, clicks=True):
        self.overrides, self.clicks, self.calls = overrides or {}, clicks, []

    def __getattr__(self, name):                       # any unknown st.* call is recorded and ignored
        def f(*a, **k):
            self.calls.append(name)
            return self
        return f

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter([self] * 4)

    # decorators
    def cache_resource(self, *a, **k):
        return a[0] if a and callable(a[0]) else (lambda fn: fn)

    cache_data = cache_resource

    # layout
    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [self] * n

    def tabs(self, names):
        return [self] * len(names)

    # inputs
    def selectbox(self, label, options, index=0, **k):
        options = list(options)
        return self.overrides.get(label, options[index])

    def radio(self, label, options, **k):
        options = list(options)
        return self.overrides.get(label, options[0])

    def number_input(self, label, min_value=None, max_value=None, value=None, *a, **k):
        return self.overrides.get(label, value)

    def button(self, *a, **k):
        return self.clicks

    def error(self, *a, **k):
        self.calls.append("ERROR")
        return self


def _run(overrides=None):
    for f in ("results/results.json", "models/app_bundle.joblib", "report/figures/figure_notes.json"):
        if not os.path.exists(f):
            raise unittest.SkipTest(f"{f} missing")
    fake = FakeSt(overrides)
    mod = types.ModuleType("streamlit")
    mod.__dict__.update({n: getattr(fake, n) for n in ("cache_resource", "cache_data", "columns", "tabs", "selectbox", "radio",
                                                       "number_input", "button", "error")})
    mod.__getattr__ = lambda name: getattr(fake, name)
    old = sys.modules.get("streamlit")
    sys.modules["streamlit"] = mod
    try:
        runpy.run_path("app.py", run_name="__main__")
    finally:
        if old is None:
            sys.modules.pop("streamlit", None)
        else:
            sys.modules["streamlit"] = old
    assert "ERROR" not in fake.calls, "app called st.error"
    return fake


def test_app_runs_forest_flat():
    f = _run()
    assert "metric" in f.calls and "dataframe" in f.calls


def test_app_runs_tree_house_and_manual_coordinates():
    _run({"Model": "tree", "Əmlak növü": "house_villa", "Ərazi (metro / rayon / qəsəbə)": "— digər / koordinatları özüm yazıram —"})


def test_app_every_figure_group_renders():
    import json
    import re
    src = open("app.py", encoding="utf-8").read()
    groups = re.findall(r'^    "([^"]+)": \[', src, re.M)
    assert len(groups) >= 8
    notes = json.load(open("report/figures/figure_notes.json", encoding="utf-8"))
    for g in groups:
        _run({"Bölmə": g})
    listed = set(re.findall(r'"([a-z_0-9]+)"', src.split("FIGURE_GROUPS = {")[1].split("\n}\n")[0]))
    assert listed <= set(notes), f"figures listed in app but missing in figure_notes.json: {listed - set(notes)}"
