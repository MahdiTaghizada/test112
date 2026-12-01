"""
run_all.py - ONE command computes every number of the project and saves it.

    python -m src.run_all            # full run
    python -m src.run_all --quick    # smoke test on thin grids (a few minutes)

Outputs
    results/*.csv, results/results.json     all numbers reported in the paper
    results/plot_data.npz, svm_histories.json   arrays the figures need
    report/tables/*.tex                     LaTeX tables (via make_report_tables)
Figures are NOT drawn here - run `python -m src.plots` (it only reads results/),
so the pictures can be restyled without retraining anything.

Protocol (unchanged): fit on TRAIN -> choose hyper-parameters on VALIDATION -> report TEST once.
Everything is seeded (SEED in data_prep.py).
"""

from __future__ import annotations

import json
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    os.chdir(root)
    from src import ablation, data_prep as dp, evaluate as ev, make_report_tables
    from src.bonuses import KMeans, PCA, RandomForest, RidgeRegression
    from src.decision_tree import DecisionTree
    from src.svm import PegasosSVM, RFFPegasosSVM
else:
    from . import ablation, data_prep as dp, evaluate as ev, make_report_tables
    from .bonuses import KMeans, PCA, RandomForest, RidgeRegression
    from .decision_tree import DecisionTree
    from .svm import PegasosSVM, RFFPegasosSVM

SEED = dp.SEED
QUICK = "--quick" in sys.argv
RES_DIR = "results"
EPOCHS, BATCH = 30, 256                 # minimum Pegasos budget (epochs) and mini-batch size
RF_TREES = 50 if not QUICK else 10      # forest size for the final comparison
PRUNE_ALPHAS = np.r_[0.0, np.geomspace(1e-7, 1e-3, 17)]


def epochs_linear(lam):
    """Pegasos needs ~1/lambda steps, so the epoch budget grows as lambda shrinks."""
    return int(min(3000, max(EPOCHS, 0.01 / lam)))


def epochs_rff(lam):
    """Same idea for the RBF (random-Fourier-feature) SVM, with a smaller cap (each epoch is 500-d)."""
    return int(min(300, max(EPOCHS, 1e-3 / lam)))


# ------------------------------------------------------------------ utilities ----
def timed(fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t


def banner(s):
    print(f"\n{'=' * 78}\n{s}\n{'=' * 78}", flush=True)


def pick(tbl, score, size, higher=True, tol=0.002, ascending=True):
    """
    Validation-only selection rule: among all configs whose validation score is within
    `tol` of the best, take the SIMPLEST (smallest `size`, or largest if ascending=False).
    """
    ok = tbl[tbl[score] >= tbl[score].max() - tol] if higher else tbl[tbl[score] <= tbl[score].min() + tol]
    return ok.sort_values(size, ascending=ascending).iloc[0]


def tree_cls_eval(m, X, y):
    return ev.classification_report(y, m.predict(X), m.predict_proba(X)[:, 1])


def shared_top_structure(ours, sk, max_depth=3):
    """Walk both trees together; count identical (feature, threshold) nodes down to `max_depth`."""
    t = sk.tree_
    matched = total = 0
    stack = [(ours.root, 0, 0)]
    while stack:
        nd, i, d = stack.pop()
        if nd.is_leaf() or d >= max_depth:
            continue
        total += 1
        if t.children_left[i] == -1:
            continue
        if nd.feature == t.feature[i] and np.isclose(nd.threshold, t.threshold[i], rtol=1e-5, atol=1e-6):
            matched += 1
            stack.append((nd.left, t.children_left[i], d + 1))
            stack.append((nd.right, t.children_right[i], d + 1))
    return matched, total


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# =============================================================== stage 1: data ====
def stage_data(R):
    banner("1. DATA: load, clean, features, split")
    df = dp.clean(dp.load_raw())
    for name, b, a in df.attrs["cleaning_log"]:
        print(f"   {name:<66s}{b:>8d} -> {a:>8d}   (-{b - a})")
    R["cleaning_log"] = [{"step": n, "before": b, "after": a} for n, b, a in df.attrs["cleaning_log"]]
    X, y, names = dp.make_features(df)
    ylog = np.log(y)
    bins = np.digitize(ylog, np.quantile(ylog, np.linspace(0, 1, 11)[1:-1]))      # price deciles
    tr, va, te = dp.split_indices(len(y), seed=SEED, strata=bins)
    yt_tr, thr = dp.make_tier_label(y[tr])                                         # TRAIN median only
    yt_va, _ = dp.make_tier_label(y[va], thr)
    yt_te, _ = dp.make_tier_label(y[te], thr)
    print(f"   rows={len(y)} features={X.shape[1]} split train/val/test = {len(tr)}/{len(va)}/{len(te)}")
    print(f"   tier threshold (train median) = {thr:,.0f} AZN")
    R["data"] = {"rows": len(y), "n_features": X.shape[1], "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                 "tier_threshold_azn": thr,
                 "premium_share": {"train": float(yt_tr.mean()), "val": float(yt_va.mean()), "test": float(yt_te.mean())},
                 "price_median": float(np.median(y)), "price_mean": float(y.mean()), "price_max": float(y.max()),
                 "missing_share": dict(zip(names, np.isnan(X).mean(0).round(4).tolist()))}
    np.savez(f"{RES_DIR}/split_indices.npz", train=tr, val=va, test=te)

    Xtr, Xva, Xte = dp.impute(X[tr], X[va], X[te])                                 # for the trees
    Ztr, Zva, Zte = dp.standardize(*[dp.log_transform(a, names) for a in (Xtr, Xva, Xte)])   # for the SVMs
    D = dict(df=df, X=X, y=y, ylog=ylog, names=names, tr=tr, va=va, te=te, thr=thr,
             yt_tr=yt_tr, yt_va=yt_va, yt_te=yt_te, Xtr=Xtr, Xva=Xva, Xte=Xte, Ztr=Ztr, Zva=Zva, Zte=Zte,
             ylog_tr=ylog[tr], ylog_va=ylog[va], ylog_te=ylog[te])
    # data for the EDA figures (a fixed random sample keeps the file small)
    rng = np.random.default_rng(SEED)
    s = rng.choice(len(y), 15000, replace=False)
    D["plot"] = dict(eda_price=y, eda_idx=s, eda_area=df["area_m2"].to_numpy(), eda_lat=df["lat"].to_numpy()[s],
                     eda_lng=df["lng"].to_numpy()[s], eda_cat=df["category"].astype(str).to_numpy(),
                     eda_rooms=df["rooms"].to_numpy())
    return D


# ========================================================= stage 2: tree study ====
def stage_tree_study(D, R):
    banner("2. TREE: hyper-parameter study (validation only)")
    Xtr, Xva = D["Xtr"], D["Xva"]
    depths = [1, 2, 3, 4, 6, 8, 10, 12, 14, 18, None] if not QUICK else [2, 6, 10, None]
    rows = []
    for crit in ["gini", "entropy"]:
        for dep in depths:
            m, tf = timed(lambda: DecisionTree("classification", crit, max_depth=dep).fit(Xtr, D["yt_tr"]))
            a, b = tree_cls_eval(m, Xtr, D["yt_tr"]), tree_cls_eval(m, Xva, D["yt_va"])
            rows.append(dict(criterion=crit, max_depth=-1 if dep is None else dep, leaves=m.get_n_leaves(), fit_s=tf,
                             train_f1=a["f1"], val_f1=b["f1"], train_acc=a["accuracy"], val_acc=b["accuracy"],
                             val_auc=b["roc_auc"]))
    T_depth = pd.DataFrame(rows)
    T_depth.to_csv(f"{RES_DIR}/tree_cls_depth_sweep.csv", index=False)
    best = pick(T_depth, "val_f1", "leaves")
    crit = best["criterion"]
    dep = None if best["max_depth"] < 0 else int(best["max_depth"])
    print(f"   best (criterion, depth) by val F1: {crit}, {dep}  (val F1={best['val_f1']:.4f})")

    leaves_grid = [1, 3, 5, 10, 20, 50, 100, 200] if not QUICK else [1, 20, 100]
    rows = []
    for msl in leaves_grid:
        m = DecisionTree("classification", crit, max_depth=dep, min_samples_leaf=msl).fit(Xtr, D["yt_tr"])
        a, b = tree_cls_eval(m, Xtr, D["yt_tr"]), tree_cls_eval(m, Xva, D["yt_va"])
        rows.append(dict(min_samples_leaf=msl, leaves=m.get_n_leaves(), train_f1=a["f1"], val_f1=b["f1"],
                         val_acc=b["accuracy"], val_auc=b["roc_auc"]))
    T_leaf = pd.DataFrame(rows)
    T_leaf.to_csv(f"{RES_DIR}/tree_cls_leaf_sweep.csv", index=False)
    CLS_CFG = dict(criterion=crit, max_depth=dep, min_samples_leaf=int(pick(T_leaf, "val_f1", "leaves")["min_samples_leaf"]))
    print(f"   FINAL classification tree config: {CLS_CFG}")

    rows = []
    for dd in depths:
        m = DecisionTree("regression", "mse", max_depth=dd).fit(Xtr, D["ylog_tr"])
        rows.append(dict(max_depth=-1 if dd is None else dd, leaves=m.get_n_leaves(),
                         train_rmse=ev.rmse(D["ylog_tr"], m.predict(Xtr)), val_rmse=ev.rmse(D["ylog_va"], m.predict(Xva)),
                         val_r2=ev.r2(D["ylog_va"], m.predict(Xva))))
    T_rdepth = pd.DataFrame(rows)
    T_rdepth.to_csv(f"{RES_DIR}/tree_reg_depth_sweep.csv", index=False)
    rb = pick(T_rdepth, "val_rmse", "leaves", higher=False)
    reg_depth = None if rb["max_depth"] < 0 else int(rb["max_depth"])
    rows = []
    for msl in leaves_grid:
        m = DecisionTree("regression", "mse", max_depth=reg_depth, min_samples_leaf=msl).fit(Xtr, D["ylog_tr"])
        rows.append(dict(min_samples_leaf=msl, leaves=m.get_n_leaves(), train_rmse=ev.rmse(D["ylog_tr"], m.predict(Xtr)),
                         val_rmse=ev.rmse(D["ylog_va"], m.predict(Xva))))
    T_rleaf = pd.DataFrame(rows)
    T_rleaf.to_csv(f"{RES_DIR}/tree_reg_leaf_sweep.csv", index=False)
    REG_CFG = dict(criterion="mse", max_depth=reg_depth,
                   min_samples_leaf=int(pick(T_rleaf, "val_rmse", "leaves", higher=False)["min_samples_leaf"]))
    print(f"   FINAL regression tree config: {REG_CFG}")

    # every stopping rule actually changes the tree
    base = DecisionTree("classification", "gini").fit(Xtr, D["yt_tr"])
    effect = [("none (full tree)", base)]
    for label, kw in [("max_depth=5", dict(max_depth=5)), ("min_samples_split=200", dict(min_samples_split=200)),
                      ("min_samples_leaf=50", dict(min_samples_leaf=50)),
                      ("min_impurity_decrease=1e-3", dict(min_impurity_decrease=1e-3))]:
        effect.append((label, DecisionTree("classification", "gini", **kw).fit(Xtr, D["yt_tr"])))
    T_eff = pd.DataFrame([dict(setting=l, depth=m.get_depth(), leaves=m.get_n_leaves(),
                               val_f1=tree_cls_eval(m, Xva, D["yt_va"])["f1"]) for l, m in effect])
    T_eff.to_csv(f"{RES_DIR}/tree_stopping_rules.csv", index=False)
    print(T_eff.to_string(index=False))
    R["tree_stopping_rules"] = T_eff.to_dict("records")

    # learning curve of the final configs
    fr = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0] if not QUICK else [0.1, 1.0]
    perm = np.random.default_rng(SEED).permutation(len(D["tr"]))
    lc = []
    for f in fr:
        i = perm[:int(f * len(perm))]
        mc = DecisionTree("classification", **CLS_CFG).fit(Xtr[i], D["yt_tr"][i])
        mr = DecisionTree("regression", **REG_CFG).fit(Xtr[i], D["ylog_tr"][i])
        lc.append(dict(n=len(i), cls_train=tree_cls_eval(mc, Xtr[i], D["yt_tr"][i])["f1"],
                       cls_val=tree_cls_eval(mc, Xva, D["yt_va"])["f1"],
                       reg_train=ev.rmse(D["ylog_tr"][i], mr.predict(Xtr[i])), reg_val=ev.rmse(D["ylog_va"], mr.predict(Xva))))
    pd.DataFrame(lc).to_csv(f"{RES_DIR}/tree_learning_curve.csv", index=False)

    # ---- NEW: minimal cost-complexity pruning of a fully grown tree
    print("   cost-complexity pruning ...", flush=True)
    full_c = DecisionTree("classification", "gini").fit(Xtr, D["yt_tr"])
    full_r = DecisionTree("regression", "mse").fit(Xtr, D["ylog_tr"])
    rows_c, rows_r = [], []
    for a in PRUNE_ALPHAS:
        tc = full_c.pruned(a) if a > 0 else full_c
        tr_ = full_r.pruned(a) if a > 0 else full_r
        met = tree_cls_eval(tc, Xva, D["yt_va"])
        rows_c.append(dict(alpha=a, leaves=tc.get_n_leaves(), depth=tc.get_depth(), val_f1=met["f1"], val_auc=met["roc_auc"],
                           train_f1=tree_cls_eval(tc, Xtr, D["yt_tr"])["f1"]))
        rows_r.append(dict(alpha=a, leaves=tr_.get_n_leaves(), depth=tr_.get_depth(),
                           train_rmse=ev.rmse(D["ylog_tr"], tr_.predict(Xtr)), val_rmse=ev.rmse(D["ylog_va"], tr_.predict(Xva))))
    T_pc, T_pr = pd.DataFrame(rows_c), pd.DataFrame(rows_r)
    T_pc.to_csv(f"{RES_DIR}/tree_cls_pruning_path.csv", index=False)
    T_pr.to_csv(f"{RES_DIR}/tree_reg_pruning_path.csv", index=False)
    CLS_ALPHA = float(pick(T_pc, "val_f1", "leaves")["alpha"])
    REG_ALPHA = float(pick(T_pr, "val_rmse", "leaves", higher=False)["alpha"])
    print(f"   FINAL pruning alphas: classification {CLS_ALPHA:.2e}, regression {REG_ALPHA:.2e}")
    pr_c, pr_r = full_c.pruned(CLS_ALPHA), full_r.pruned(REG_ALPHA)
    R["pruning"] = {"cls_alpha": CLS_ALPHA, "reg_alpha": REG_ALPHA,
                    "cls_leaves": [full_c.get_n_leaves(), pr_c.get_n_leaves()],
                    "reg_leaves": [full_r.get_n_leaves(), pr_r.get_n_leaves()]}
    R["configs"] = {"tree_cls": CLS_CFG, "tree_reg": REG_CFG}
    return CLS_CFG, REG_CFG, pr_c, pr_r


# ========================================================== stage 3: SVM study ====
def stage_svm_study(D, R):
    banner("3. SVM: lambda / gamma / schedule study (validation only)")
    Ztr, Zva = D["Ztr"], D["Zva"]
    yt_tr, yt_va = D["yt_tr"], D["yt_va"]
    lams = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1] if not QUICK else [1e-5, 1e-3, 1e-1]
    rows, hist = [], {}
    for lam in lams:
        m = PegasosSVM(lambda_=lam, n_epochs=epochs_linear(lam), batch_size=BATCH, random_state=SEED).fit(Ztr, yt_tr)
        hist[lam] = m.history_
        gap = abs(m.last_iterate_objective_ - m.objective_) / m.objective_
        pr = m.predict(Zva)
        rows.append(dict(lambda_=lam, epochs=epochs_linear(lam), w_norm=m.w_norm_, margin_width=m.margin_width_,
                         n_support=len(m.support_), train_objective=m.objective_, last_iter_gap=gap,
                         converged=bool(gap < 0.05), val_f1=ev.precision_recall_f1(yt_va, pr)[2],
                         val_acc=ev.accuracy(yt_va, pr), val_auc=ev.roc_auc(yt_va, m.decision_function(Zva))))
    T_lam = pd.DataFrame(rows)
    T_lam.to_csv(f"{RES_DIR}/svm_lambda_sweep.csv", index=False)
    print(T_lam.to_string(index=False))
    lin_lam = float(pick(T_lam, "val_f1", "lambda_", ascending=False)["lambda_"])

    sched = {}
    for name, kw in [("pegasos 1/(lambda t)", dict(lr_schedule="pegasos")),
                     ("invscaling 0.5/sqrt(t)", dict(lr_schedule="invscaling", eta0=0.5)),
                     ("constant 0.01", dict(lr_schedule="constant", eta0=0.01))]:
        m = PegasosSVM(lambda_=lin_lam, n_epochs=epochs_linear(lin_lam), batch_size=BATCH, random_state=SEED, **kw).fit(Ztr, yt_tr)
        sched[name] = (m.history_, m.objective_, ev.precision_recall_f1(yt_va, m.predict(Zva))[2])
    ep = {}
    for e in [1, 5, 30]:
        m = PegasosSVM(lambda_=lin_lam, n_epochs=e, batch_size=BATCH, random_state=SEED).fit(Ztr, yt_tr)
        ep[e] = (m.objective_, ev.precision_recall_f1(yt_va, m.predict(Zva))[2])
    R["svm_schedules"] = {k: {"final_objective": v[1], "val_f1": v[2]} for k, v in sched.items()}
    R["svm_epochs"] = {str(k): {"final_objective": v[0], "val_f1": v[1]} for k, v in ep.items()}

    gammas = [0.005, 0.02, 0.05, 0.1] if not QUICK else [0.02, 0.1]
    lam_rff = [1e-5, 1e-4, 1e-3] if not QUICK else [1e-4]
    rows = []
    for g in gammas:
        for lam in lam_rff:
            m = RFFPegasosSVM(gamma=g, n_components=500, lambda_=lam, n_epochs=epochs_rff(lam), batch_size=BATCH,
                              random_state=SEED).fit(Ztr, yt_tr)
            rows.append(dict(gamma=g, lambda_=lam, epochs=epochs_rff(lam), margin_width=m.margin_width_,
                             train_objective=m.objective_, val_f1=ev.precision_recall_f1(yt_va, m.predict(Zva))[2],
                             val_auc=ev.roc_auc(yt_va, m.decision_function(Zva))))
    T_rff = pd.DataFrame(rows)
    T_rff.to_csv(f"{RES_DIR}/svm_rff_sweep.csv", index=False)
    print(T_rff.to_string(index=False))
    br = T_rff.sort_values("val_f1", ascending=False).iloc[0]
    cfg = dict(lin_lam=lin_lam, rff_g=float(br["gamma"]), rff_lam=float(br["lambda_"]))
    cfg["ep_lin"], cfg["ep_rff"] = epochs_linear(lin_lam), epochs_rff(cfg["rff_lam"])
    print(f"   FINAL linear SVM lambda={lin_lam:g}; RBF-SVM gamma={cfg['rff_g']}, lambda={cfg['rff_lam']:g}")
    with open(f"{RES_DIR}/svm_histories.json", "w") as fh:
        json.dump({"lambda": {f"{k:g}": [list(map(float, r)) for r in v] for k, v in hist.items()},
                   "schedules": {k: [list(map(float, r)) for r in v[0]] for k, v in sched.items()},
                   "linear_lambda": lin_lam}, fh)
    return cfg


# ===================================================== stage 4: final test models ====
def stage_final(D, R, CLS_CFG, REG_CFG, pr_c, pr_r, SV):
    from sklearn.linear_model import SGDClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    banner("4. FINAL MODELS (train) + sklearn baselines, evaluated on TEST")
    Xtr, Xva, Xte, Ztr, Zte = D["Xtr"], D["Xva"], D["Xte"], D["Ztr"], D["Zte"]
    yt_tr, yt_te, ylog_tr, ylog_te = D["yt_tr"], D["yt_te"], D["ylog_tr"], D["ylog_te"]
    names, tr, te = D["names"], D["tr"], D["te"]
    lin_lam, g, rlam = SV["lin_lam"], SV["rff_g"], SV["rff_lam"]

    ours_tc, t_tc = timed(lambda: DecisionTree("classification", **CLS_CFG).fit(Xtr, yt_tr))
    ours_tr, t_tr = timed(lambda: DecisionTree("regression", **REG_CFG).fit(Xtr, ylog_tr))
    sk_tc, sk_tc_fit = timed(lambda: DecisionTreeClassifier(criterion=CLS_CFG["criterion"], max_depth=CLS_CFG["max_depth"],
                                                           min_samples_leaf=CLS_CFG["min_samples_leaf"], random_state=SEED).fit(Xtr, yt_tr))
    sk_tr, sk_tr_fit = timed(lambda: DecisionTreeRegressor(max_depth=REG_CFG["max_depth"], min_samples_leaf=REG_CFG["min_samples_leaf"],
                                                          random_state=SEED).fit(Xtr, ylog_tr))
    lin, lin_fit = timed(lambda: PegasosSVM(lambda_=lin_lam, n_epochs=SV["ep_lin"], batch_size=BATCH, random_state=SEED).fit(Ztr, yt_tr))
    rbf, rbf_fit = timed(lambda: RFFPegasosSVM(gamma=g, n_components=500, lambda_=rlam, n_epochs=SV["ep_rff"], batch_size=BATCH,
                                              random_state=SEED).fit(Ztr, yt_tr))
    mk_sgd = lambda avg: Pipeline([("scale", StandardScaler()), ("clf", SGDClassifier(
        loss="hinge", penalty="l2", alpha=lin_lam, max_iter=SV["ep_lin"], tol=None, random_state=SEED, average=avg))])
    sgd, sgd_plain = mk_sgd(True), mk_sgd(False)
    Ltr, Lte = dp.log_transform(Xtr, names), dp.log_transform(Xte, names)
    _, sgd_fit = timed(lambda: sgd.fit(Ltr, yt_tr))
    _, sgd_plain_fit = timed(lambda: sgd_plain.fit(Ltr, yt_tr))
    n_sub = 15000 if not QUICK else 3000
    sub = np.random.default_rng(SEED).choice(len(tr), n_sub, replace=False)
    C_match = 1.0 / (rlam * n_sub)
    svc = Pipeline([("scale", StandardScaler()), ("clf", SVC(kernel="rbf", gamma=g, C=C_match))])
    _, svc_fit = timed(lambda: svc.fit(Ltr[sub], yt_tr[sub]))
    rbf_sub, rbf_sub_fit = timed(lambda: RFFPegasosSVM(gamma=g, n_components=500, lambda_=rlam, n_epochs=SV["ep_rff"],
                                                      batch_size=BATCH, random_state=SEED).fit(Ztr[sub], yt_tr[sub]))
    # NEW models: pruned trees and a real random forest
    pr_c_fit = timed(lambda: DecisionTree("classification", "gini").fit(Xtr, yt_tr))[1]
    rf_c, rf_c_fit = timed(lambda: RandomForest("classification", n_estimators=RF_TREES, max_depth=None, min_samples_leaf=3,
                                               oob=True, random_state=SEED).fit(Xtr, yt_tr))
    rf_r, rf_r_fit = timed(lambda: RandomForest("regression", n_estimators=RF_TREES, max_depth=None, min_samples_leaf=3,
                                               oob=True, random_state=SEED).fit(Xtr, ylog_tr))
    print(f"   random forests fitted: classification {rf_c_fit:.1f}s, regression {rf_r_fit:.1f}s")

    P = {}

    def add(key, model, X_, fit_s, proba=True):
        pred, t_pred = timed(model.predict, X_)
        score = model.predict_proba(X_)[:, 1] if proba else model.decision_function(X_)
        P[key] = dict(pred=pred, score=score, fit=fit_s, pred_s=t_pred)

    add("tree_cls", ours_tc, Xte, t_tc)
    add("tree_pruned", pr_c, Xte, pr_c_fit)
    add("rf", rf_c, Xte, rf_c_fit)
    add("sk_tree_cls", sk_tc, Xte, sk_tc_fit)
    add("svm_lin", lin, Zte, lin_fit, proba=False)
    add("sk_sgd", sgd, Lte, sgd_fit, proba=False)
    add("sk_sgd_plain", sgd_plain, Lte, sgd_plain_fit, proba=False)
    add("svm_rbf", rbf, Zte, rbf_fit, proba=False)
    add("svm_rbf_sub", rbf_sub, Zte, rbf_sub_fit, proba=False)
    add("sk_svc_sub", svc, Lte, svc_fit, proba=False)
    NAMES_B = {"tree_cls": "Ours: decision tree", "tree_pruned": "Ours: pruned tree (CCP)", "rf": f"Ours: random forest ({RF_TREES} trees)",
               "sk_tree_cls": "sklearn DecisionTreeClassifier", "svm_lin": "Ours: Pegasos linear SVM",
               "sk_sgd": "sklearn SGDClassifier (hinge, averaged)", "sk_sgd_plain": "sklearn SGDClassifier (hinge, no averaging)",
               "svm_rbf": "Ours: Pegasos + RFF (RBF) SVM", "svm_rbf_sub": f"Ours: RFF SVM (n={n_sub} subsample)",
               "sk_svc_sub": f"sklearn SVC-RBF (n={n_sub} subsample)"}
    n_boot = 200 if not QUICK else 20
    tabB = {}
    for k, v in P.items():
        met = ev.classification_report(yt_te, v["pred"], v["score"])
        lo, hi = ev.bootstrap_ci(lambda a, b: ev.precision_recall_f1(a, b)[2], yt_te, v["pred"], n_boot=n_boot, seed=SEED)
        met.update(f1_ci_low=lo, f1_ci_high=hi, fit_s=v["fit"], predict_s=v["pred_s"])
        tabB[NAMES_B[k]] = met
    maj = np.zeros_like(yt_te)
    tabB["Baseline: always 'standard'"] = {**ev.classification_report(yt_te, maj, np.zeros(len(maj))), "fit_s": 0.0, "predict_s": 0.0}

    # ---- Task A (regression): our trees, forest, ridge baseline, constant baseline
    ridge_best = min([(ev.rmse(D["ylog_va"], RidgeRegression(lam).fit(Ztr, ylog_tr).predict(D["Zva"])), lam)
                      for lam in [0.01, 0.1, 1.0, 10.0, 100.0]])
    ridge = RidgeRegression(ridge_best[1]).fit(Ztr, ylog_tr)
    pa = dict(tree=ours_tr.predict(Xte), sk=sk_tr.predict(Xte), pruned=pr_r.predict(Xte), rf=rf_r.predict(Xte), ridge=ridge.predict(Zte))
    tabA = {}
    for name, p, fit_s in [("Ours: decision tree", pa["tree"], t_tr), ("Ours: pruned tree (CCP)", pa["pruned"], 0.0),
                           (f"Ours: random forest ({RF_TREES} trees)", pa["rf"], rf_r_fit),
                           ("sklearn DecisionTreeRegressor", pa["sk"], sk_tr_fit), ("Ours: Ridge regression", pa["ridge"], 0.0),
                           ("Baseline: train-mean log price", np.full(len(te), ylog_tr.mean()), 0.0)]:
        met = ev.regression_report(ylog_te, p)
        lo, hi = ev.bootstrap_ci(lambda a, b: ev.rmse(np.exp(a), np.exp(b)), ylog_te, p, n_boot=n_boot, seed=SEED)
        met.update(rmse_azn_ci_low=lo, rmse_azn_ci_high=hi, fit_s=fit_s)
        tabA[name] = met
    print("\n--- TASK A (regression) on TEST ---")
    ev.compare(tabA)
    print("\n--- TASK B (price tier) on TEST ---")
    ev.compare({k: {m: v[m] for m in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fit_s", "predict_s"]}
                for k, v in tabB.items()})
    pd.DataFrame(tabA).T.to_csv(f"{RES_DIR}/test_results_taskA.csv")
    pd.DataFrame(tabB).T.to_csv(f"{RES_DIR}/test_results_taskB.csv")
    R["test_taskA"], R["test_taskB"] = tabA, tabB
    R["configs"].update(svm_linear_lambda=lin_lam, svm_rbf={"gamma": g, "lambda": rlam, "n_components": 500},
                        epochs_linear=SV["ep_lin"], epochs_rff=SV["ep_rff"], batch=BATCH, svc_C_matched=C_match,
                        random_forest={"n_trees": RF_TREES, "min_samples_leaf": 3, "max_depth": None,
                                       "max_features_cls": "sqrt(d)", "max_features_reg": "d/3"},
                        ridge_lambda=ridge_best[1], n_subsample=n_sub)

    # ---- how similar are our trees and sklearn's?
    agree = {"cls_pred_agreement": float(np.mean(P["tree_cls"]["pred"] == P["sk_tree_cls"]["pred"])),
             "cls_depth": (ours_tc.get_depth(), int(sk_tc.get_depth())), "cls_leaves": (ours_tc.get_n_leaves(), int(sk_tc.get_n_leaves())),
             "cls_top3_nodes_matched": shared_top_structure(ours_tc, sk_tc, 3),
             "reg_pred_max_abs_diff_log": float(np.abs(pa["tree"] - pa["sk"]).max()),
             "reg_pred_agreement_1e-6": float(np.mean(np.abs(pa["tree"] - pa["sk"]) < 1e-6)),
             "reg_depth": (ours_tr.get_depth(), int(sk_tr.get_depth())), "reg_leaves": (ours_tr.get_n_leaves(), int(sk_tr.get_n_leaves())),
             "reg_top3_nodes_matched": shared_top_structure(ours_tr, sk_tr, 3),
             "svm_lin_vs_sgd_pred_agreement": float(np.mean(P["svm_lin"]["pred"] == P["sk_sgd"]["pred"])),
             "svm_rbf_sub_vs_svc_pred_agreement": float(np.mean(P["svm_rbf_sub"]["pred"] == P["sk_svc_sub"]["pred"]))}
    rows = []
    for dep in [3, 6, 10, None]:
        a_ = DecisionTree("classification", CLS_CFG["criterion"], max_depth=dep).fit(Xtr, yt_tr)
        b_ = DecisionTreeClassifier(criterion=CLS_CFG["criterion"], max_depth=dep, random_state=SEED).fit(Xtr, yt_tr)
        c_ = DecisionTree("regression", "mse", max_depth=dep).fit(Xtr, ylog_tr)
        d_ = DecisionTreeRegressor(max_depth=dep, random_state=SEED).fit(Xtr, ylog_tr)
        rows.append(dict(max_depth=-1 if dep is None else dep, cls_pred_agree=float(np.mean(a_.predict(Xte) == b_.predict(Xte))),
                         cls_leaves_ours=a_.get_n_leaves(), cls_leaves_sk=int(b_.get_n_leaves()),
                         reg_pred_agree=float(np.mean(np.abs(c_.predict(Xte) - d_.predict(Xte)) < 1e-6)),
                         reg_leaves_ours=c_.get_n_leaves(), reg_leaves_sk=int(d_.get_n_leaves())))
    T_agree = pd.DataFrame(rows)
    T_agree.to_csv(f"{RES_DIR}/agreement_by_depth.csv", index=False)
    R["agreement_by_depth"], R["agreement"] = T_agree.to_dict("records"), agree
    print(T_agree.round(4).to_string(index=False))

    # ---- random-forest diagnostics
    ns = [n for n in [1, 2, 5, 10, 20, 30, 50] if n <= RF_TREES]
    st_r, st_c = rf_r.staged_output(Xte, ns), rf_c.staged_output(Xte, ns)
    sv_ok = ~np.isnan(rf_r.oob_pred_)
    oob_c_ok = ~np.isnan(rf_c.oob_pred_)
    R["random_forest"] = {
        "n_trees": ns,
        "test_rmse_log": [ev.rmse(ylog_te, st_r[b]) for b in ns],
        "test_f1": [ev.precision_recall_f1(yt_te, (st_c[b] >= 0.5).astype(int))[2] for b in ns],
        "test_auc": [ev.roc_auc(yt_te, st_c[b]) for b in ns],
        "oob_rmse_log": ev.rmse(ylog_tr[sv_ok], rf_r.oob_pred_[sv_ok]), "oob_r2_log": ev.r2(ylog_tr[sv_ok], rf_r.oob_pred_[sv_ok]),
        "oob_f1": ev.precision_recall_f1(yt_tr[oob_c_ok], (rf_c.oob_pred_[oob_c_ok] >= 0.5).astype(int))[2],
        "oob_coverage": [rf_r.oob_coverage_, rf_c.oob_coverage_],
        "leaves_per_tree": [float(np.mean([t.get_n_leaves() for t in rf_r.estimators_])),
                            float(np.mean([t.get_n_leaves() for t in rf_c.estimators_]))]}
    print("   RF: ", {k: v for k, v in R["random_forest"].items() if k.startswith("oob")})

    # ---- importances
    imp = {"tree_cls": ours_tc.feature_importances_, "tree_reg": ours_tr.feature_importances_,
           "pruned_cls": pr_c.feature_importances_, "pruned_reg": pr_r.feature_importances_,
           "rf_cls": rf_c.feature_importances_, "rf_reg": rf_r.feature_importances_}
    R["importance"] = {k: dict(zip(names, v.round(4).tolist())) for k, v in imp.items()}
    R["importance"].update(svm_weights=dict(zip(names, lin.w.round(4).tolist())), svm_bias=lin.b,
                           svm_linear_margin=lin.margin_width_, svm_linear_w_norm=lin.w_norm_,
                           svm_linear_n_support=int(len(lin.support_)), svm_rbf_margin=rbf.margin_width_,
                           svm_rbf_n_support=int(len(rbf.support_)))
    R["confusion"] = {k: ev.confusion_matrix(yt_te, P[k]["pred"]).tolist() for k in P}
    with open(f"{RES_DIR}/tree_top_cls.json", "w") as fh:
        json.dump(pr_c.to_dict(names, max_depth=3), fh)
    with open(f"{RES_DIR}/tree_top_reg.json", "w") as fh:
        json.dump(pr_r.to_dict(names, max_depth=3), fh)

    # plot data for the evaluation figures
    PL = D["plot"]
    PL.update(yt_te=yt_te, ylog_te=ylog_te, plog_tree=pa["tree"], plog_pruned=pa["pruned"], plog_rf=pa["rf"],
              names=np.array(names), thr=D["thr"], ns_rf=np.array(ns))
    for k in P:
        PL[f"score_{k}"], PL[f"pred_{k}"] = P[k]["score"], P[k]["pred"]

    models = dict(ours_tc=ours_tc, ours_tr=ours_tr, pr_c=pr_c, pr_r=pr_r, rf_c=rf_c, rf_r=rf_r, sgd=sgd, lin=lin, rbf=rbf)
    return models, P, pa, ridge, ridge_best


# ============================================================ stage 5: CV, scaling ====
def stage_cv_and_scaling(D, R, CLS_CFG, REG_CFG, SV):
    from sklearn.linear_model import SGDClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    banner("5. 5-FOLD CROSS-VALIDATION (train+val pool; preprocessing + tier threshold fitted inside each fold)")
    X, y, ylog, names = D["X"], D["y"], D["ylog"], D["names"]
    lin_lam, g, rlam = SV["lin_lam"], SV["rff_g"], SV["rff_lam"]
    pool = np.concatenate([D["tr"], D["va"]])
    K = 5 if not QUICK else 3

    def prep(a, b):
        return dp.impute(X[a], X[b])

    def prep_s(a, b):
        A, B = prep(a, b)
        return dp.standardize(dp.log_transform(A, names), dp.log_transform(B, names))

    def cv_cls(kind):
        def f(i, j):
            a, b = pool[i], pool[j]
            yt_a, thr = dp.make_tier_label(y[a])
            yt_b, _ = dp.make_tier_label(y[b], thr)
            if kind == "tree":
                A, B = prep(a, b)
                m = DecisionTree("classification", **CLS_CFG).fit(A, yt_a)
                r = ev.classification_report(yt_b, m.predict(B), m.predict_proba(B)[:, 1])
            elif kind == "sk_tree":
                A, B = prep(a, b)
                m = DecisionTreeClassifier(criterion=CLS_CFG["criterion"], max_depth=CLS_CFG["max_depth"],
                                           min_samples_leaf=CLS_CFG["min_samples_leaf"], random_state=SEED).fit(A, yt_a)
                r = ev.classification_report(yt_b, m.predict(B), m.predict_proba(B)[:, 1])
            elif kind == "svm":
                A, B = prep_s(a, b)
                m = PegasosSVM(lambda_=lin_lam, n_epochs=SV["ep_lin"], batch_size=BATCH, random_state=SEED).fit(A, yt_a)
                r = ev.classification_report(yt_b, m.predict(B), m.decision_function(B))
            elif kind == "sgd":
                A, B = prep(a, b)
                A, B = dp.log_transform(A, names), dp.log_transform(B, names)
                m = Pipeline([("s", StandardScaler()), ("c", SGDClassifier(loss="hinge", alpha=lin_lam, max_iter=SV["ep_lin"],
                                                                           tol=None, random_state=SEED, average=True))]).fit(A, yt_a)
                r = ev.classification_report(yt_b, m.predict(B), m.decision_function(B))
            else:
                A, B = prep_s(a, b)
                m = RFFPegasosSVM(gamma=g, n_components=500, lambda_=rlam, n_epochs=SV["ep_rff"], batch_size=BATCH,
                                  random_state=SEED).fit(A, yt_a)
                r = ev.classification_report(yt_b, m.predict(B), m.decision_function(B))
            return {k: r[k] for k in ["accuracy", "f1", "roc_auc"]}
        return f

    def cv_reg(kind):
        def f(i, j):
            a, b = pool[i], pool[j]
            A, B = prep(a, b)
            if kind == "tree":
                m = DecisionTree("regression", **REG_CFG).fit(A, ylog[a])
            else:
                m = DecisionTreeRegressor(max_depth=REG_CFG["max_depth"], min_samples_leaf=REG_CFG["min_samples_leaf"],
                                          random_state=SEED).fit(A, ylog[a])
            r = ev.regression_report(ylog[b], m.predict(B))
            return {k: r[k] for k in ["rmse_log", "r2_log", "rmse_azn", "mae_azn"]}
        return f

    st = np.digitize(ylog[pool], np.quantile(ylog[pool], np.linspace(0, 1, 6)[1:-1]))
    NB = {"tree": "Ours: decision tree", "sk_tree": "sklearn DecisionTreeClassifier", "svm": "Ours: Pegasos linear SVM",
          "sgd": "sklearn SGDClassifier (hinge, averaged)", "rbf": "Ours: Pegasos + RFF (RBF) SVM"}
    cvA = {"Ours: decision tree": ev.cross_validate(cv_reg("tree"), len(pool), K, SEED, st),
           "sklearn DecisionTreeRegressor": ev.cross_validate(cv_reg("sk"), len(pool), K, SEED, st)}
    cvB = {NB[k]: ev.cross_validate(cv_cls(k), len(pool), K, SEED, st) for k in NB}
    print("\n--- CV Task A ---")
    ev.compare(cvA)
    print("\n--- CV Task B ---")
    ev.compare(cvB)
    R["cv_taskA"], R["cv_taskB"] = cvA, cvB
    for name, cv in [("A", cvA), ("B", cvB)]:
        pd.DataFrame({k: {m: f"{v[0]:.4g} +/- {v[1]:.2g}" for m, v in d_.items()} for k, d_ in cv.items()}).T.to_csv(
            f"{RES_DIR}/cv_task{name}.csv")


def stage_scaling(D, R, CLS_CFG, SV, sgd_fit_fn):
    from sklearn.tree import DecisionTreeClassifier

    banner("6. FIT-TIME SCALING")
    Xtr, Ztr, yt_tr, names = D["Xtr"], D["Ztr"], D["yt_tr"], D["names"]
    perm = np.random.default_rng(SEED).permutation(len(Xtr))
    ns = [2000, 5000, 10000, 20000, len(Xtr)] if not QUICK else [2000, 5000]
    rows = []
    Ltr = dp.log_transform(Xtr, names)
    for n_ in ns:
        i = perm[:n_]
        rows.append(dict(n=n_,
                         ours_tree=timed(lambda: DecisionTree("classification", **CLS_CFG).fit(Xtr[i], yt_tr[i]))[1],
                         sk_tree=timed(lambda: DecisionTreeClassifier(criterion=CLS_CFG["criterion"], max_depth=CLS_CFG["max_depth"],
                                                                     min_samples_leaf=CLS_CFG["min_samples_leaf"], random_state=SEED).fit(Xtr[i], yt_tr[i]))[1],
                         ours_pegasos=timed(lambda: PegasosSVM(lambda_=SV["lin_lam"], n_epochs=SV["ep_lin"], batch_size=BATCH,
                                                              random_state=SEED).fit(Ztr[i], yt_tr[i]))[1],
                         sk_sgd=timed(lambda: sgd_fit_fn(Ltr[i], yt_tr[i]))[1]))
    T = pd.DataFrame(rows)
    T.to_csv(f"{RES_DIR}/fit_time_scaling.csv", index=False)
    print(T.round(3).to_string(index=False))


# ======================================================== stage 7: error analysis ====
def stage_errors(D, R, P, pa, models):
    banner("7. ERROR ANALYSIS")
    df, y, te, tr, thr = D["df"], D["y"], D["te"], D["tr"], D["thr"]
    dte = df.iloc[te].reset_index(drop=True).assign(y=y[te], pred=np.exp(pa["tree"]), ylog=D["ylog_te"], plog=pa["tree"])
    dte["ape"] = np.abs(dte.pred - dte.y) / dte.y
    dte["dec"] = pd.qcut(dte.y, 10, labels=False, duplicates="drop")
    by_dec = dte.groupby("dec").agg(n=("y", "size"), price_med=("y", "median"), mdape=("ape", "median"))
    by_dec["mean_signed_pct_err"] = dte.groupby("dec").apply(lambda g_: float(((g_.pred - g_.y) / g_.y).mean()), include_groups=False)
    by_cat = dte.groupby("category").agg(n=("y", "size"), mdape=("ape", "median"))
    by_cat["rmse_log"] = dte.groupby("category").apply(lambda g_: ev.rmse(g_.ylog, g_.plog), include_groups=False)
    top1 = dte[dte.y >= dte.y.quantile(0.99)]
    lux = {"n": int(len(top1)), "mean_signed_pct_err": float(((top1.pred - top1.y) / top1.y).mean()), "mdape": float(top1.ape.median())}
    train_cnt = df.iloc[tr]["location"].value_counts()
    dte["loc_train_n"] = dte["location"].map(train_cnt).fillna(0).astype(int)
    sparse, dense = dte[dte.loc_train_n < 30], dte[dte.loc_train_n >= 300]
    sp = {"sparse_lt30_n": int(len(sparse)), "sparse_mdape": float(sparse.ape.median()) if len(sparse) else None,
          "dense_ge300_n": int(len(dense)), "dense_mdape": float(dense.ape.median())}
    by_loc = dte.groupby("location").agg(n=("y", "size"), mdape=("ape", "median"), train_n=("loc_train_n", "first"))
    worst = by_loc.query("n >= 15").sort_values("mdape", ascending=False).head(8)
    by_dec.to_csv(f"{RES_DIR}/errors_taskA_by_price_decile.csv")
    by_cat.to_csv(f"{RES_DIR}/errors_taskA_by_category.csv")
    worst.to_csv(f"{RES_DIR}/errors_taskA_worst_locations.csv")
    by_loc.query("n >= 5").to_csv(f"{RES_DIR}/errors_taskA_by_location.csv")
    R["errors_A"] = {"luxury_top1pct": lux, "sparse_vs_dense_locations": sp, "median_ape_overall": float(dte.ape.median())}
    print("   median APE overall:", round(float(dte.ape.median()), 3), "| luxury top-1%:", lux)

    # Task B: where do the errors sit?
    dte["rel"] = np.log(dte.y / thr)
    cuts = [-5, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 5]
    bins_rel = pd.cut(dte.rel, cuts)
    near = dte.rel.abs() < 0.1
    keys = ["tree_cls", "tree_pruned", "rf", "svm_lin", "svm_rbf"]
    err_rows, EB = [], {}
    for k in keys:
        dte[f"wrong_{k}"] = (P[k]["pred"] != D["yt_te"]).astype(int)
        e = dte.groupby(bins_rel, observed=True)[f"wrong_{k}"].mean()
        for iv, v in e.items():
            err_rows.append(dict(model=k, lo=iv.left, hi=iv.right, error_rate=float(v)))
        EB[k] = {"error_rate": float(dte[f"wrong_{k}"].mean()),
                 "error_rate_within_10pct_of_threshold": float(dte.loc[near, f"wrong_{k}"].mean()),
                 "share_of_errors_within_10pct_of_threshold": float(dte.loc[near, f"wrong_{k}"].sum() / max(dte[f"wrong_{k}"].sum(), 1)),
                 "error_by_category": dte.groupby("category")[f"wrong_{k}"].mean().round(4).to_dict()}
    EB["near_threshold_share_of_test"] = float(near.mean())
    R["errors_B"] = EB
    pd.DataFrame(err_rows).to_csv(f"{RES_DIR}/errors_taskB_by_threshold_distance.csv", index=False)
    pd.DataFrame({k: dte.groupby("category")[f"wrong_{k}"].mean() for k in keys}).to_csv(f"{RES_DIR}/errors_taskB_by_category.csv")
    print("   Task B error rates:", {k: round(EB[k]["error_rate"], 4) for k in keys})
    return dte


# ============================================================= stage 8: bonuses ====
def stage_geo(D, R, dte, ridge, ridge_best, ridge_metrics_key="Ours: Ridge regression"):
    banner("8. BONUS: geospatial K-Means + PCA")
    df, tr = D["df"], D["tr"]
    coords_tr = np.column_stack([df.iloc[tr]["lat"].values, df.iloc[tr]["lng"].values])
    km = KMeans(n_clusters=5, random_state=SEED).fit(coords_tr)
    dte["geo_cluster"] = km.predict(np.column_stack([dte["lat"].values, dte["lng"].values]))
    stats = dte.groupby("geo_cluster").agg(listings=("y", "size"), median_price=("y", "median"), mdape=("ape", "median"),
                                           misclassified_pct=("wrong_tree_cls", lambda s: float(s.mean() * 100)))
    print(stats.round(2).to_string())
    pca = PCA(n_components=2).fit(D["Ztr"])
    print(f"   PCA explained variance (top 2): {pca.explained_variance_ratio_}")
    stats.to_csv(f"{RES_DIR}/geo_cluster_stats.csv")
    R["bonus_problem_8_ridge"] = {"best_lambda": ridge_best[1], "test_metrics": R["test_taskA"][ridge_metrics_key]}
    R["bonus_problem_10_geo"] = stats.to_dict("index")
    R["bonus_problem_10_pca_var"] = [float(v) for v in pca.explained_variance_ratio_]
    return dict(geo_lat=dte["lat"].to_numpy(), geo_lng=dte["lng"].to_numpy(), geo_cluster=dte["geo_cluster"].to_numpy(),
                geo_centers=km.cluster_centers_)


# ==================================================================== main ====
CKPT = f"{RES_DIR}/.checkpoint.pkl"


def main() -> None:
    """
    Runs the stages in order.  After every stage the state is pickled, so an interrupted run
    can continue with `python -m src.run_all --resume` instead of starting from scratch.
    """
    import pickle

    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs("report/figures", exist_ok=True)
    np.random.seed(SEED)
    S = {"done": [], "R": {"seed": SEED, "quick": QUICK}, "elapsed": 0.0}
    if "--resume" in sys.argv and os.path.exists(CKPT):
        S = pickle.load(open(CKPT, "rb"))
        print(f"   resuming after stages: {S['done']}", flush=True)
    R = S["R"]

    def run(name, fn):
        if name in S["done"]:
            return
        t = time.time()
        fn()
        S["done"].append(name)
        S["elapsed"] += time.time() - t
        pickle.dump(S, open(CKPT, "wb"))

    def st_data():
        S["D"] = stage_data(R)

    def st_tree():
        S["CLS"], S["REG"], S["pr_c"], S["pr_r"] = stage_tree_study(S["D"], R)

    def st_svm():
        S["SV"] = stage_svm_study(S["D"], R)

    def st_final():
        S["models"], S["P"], S["pa"], S["ridge"], S["ridge_best"] = stage_final(
            S["D"], R, S["CLS"], S["REG"], S["pr_c"], S["pr_r"], S["SV"])

    def st_cv():
        stage_cv_and_scaling(S["D"], R, S["CLS"], S["REG"], S["SV"])

    def st_scale():
        sgd = S["models"]["sgd"]
        stage_scaling(S["D"], R, S["CLS"], S["SV"], lambda A, b: sgd.fit(A, b))

    def st_err():
        S["dte"] = stage_errors(S["D"], R, S["P"], S["pa"], S["models"])

    def st_geo():
        S["D"]["plot"].update(stage_geo(S["D"], R, S["dte"], S["ridge"], S["ridge_best"]))

    for name, fn in [("data", st_data), ("tree", st_tree), ("svm", st_svm), ("final", st_final), ("cv", st_cv),
                     ("scaling", st_scale), ("errors", st_err), ("geo", st_geo)]:
        run(name, fn)

    R["runtime_minutes"] = round(S["elapsed"] / 60, 1)
    np.savez_compressed(f"{RES_DIR}/plot_data.npz", **S["D"]["plot"])
    with open(f"{RES_DIR}/results.json", "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(R), fh, indent=2, ensure_ascii=False)
    ablation.main()                                   # validation-only feature study -> results/feature_ablation.csv
    make_report_tables.main()
    if os.path.exists(CKPT):
        os.remove(CKPT)
    banner(f"DONE in {R['runtime_minutes']} min. Numbers: {RES_DIR}/  -> now run `python -m src.plots` for the figures")


if __name__ == "__main__":
    main()
