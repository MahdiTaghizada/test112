"""
make_report_tables.py - results/*.json|csv  ->  LaTeX tables and number macros (report/tables/*.tex).

Called at the end of run_all.py, so every number in the report's tables is produced by code.
`numbers.tex` holds the machine-dependent numbers (timings) as macros, so the prose of the report
never needs to be edited by hand after a re-run.
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.labels import model_az
else:
    from .labels import model_az

RES, OUT = "results", "report/tables"


def esc(s) -> str:
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def pm(v, d=3):
    return f"${v[0]:.{d}f}\\pm{v[1]:.{d}f}$"


def write(name, text):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.tex", "w", encoding="utf-8") as fh:
        fh.write(text)


def table(cols, header, rows, extra=""):
    return (f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule\n{header} \\\\\n\\midrule\n" + extra + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n")


def main() -> None:
    R = json.load(open(f"{RES}/results.json", encoding="utf-8"))
    D = R["data"]
    sp = lambda x: f"{x:,}".replace(",", "\\,")

    # ---- cleaning log
    labels = ["Xam sətirlər", "Eyni elanın təkrar skreypinqləri", "Qeyri-yaşayış (torpaq, qaraj, ofis, kommersiya)",
              "Sahə 15--1000 m$^2$ xaricində", "Qiymət 5k--10M AZN xaricində", "Qiymət/m$^2$ 200--15k AZN xaricində",
              "Koordinatlar Azərbaycandan kənarda", "Yaxın təkrar elanlar"]
    rows = [f"{lab} & {sp(c['before'] - c['after'])} & {sp(c['after'])} \\\\" for lab, c in zip(labels, R["cleaning_log"])]
    rows[0] = f"{labels[0]} & -- & {sp(R['cleaning_log'][0]['after'])} \\\\"
    write("cleaning", table("lrr", "Addım & Silinən & Qalan", rows))

    # ---- dataset summary
    ps = D["premium_share"]
    write("data", table("lr", "Göstərici & Qiymət", [
        f"Sətirlər (təmizlikdən sonra) & {sp(D['rows'])} \\\\", f"İstifadə olunan xüsusiyyətlər & {D['n_features']} \\\\",
        f"Təlim / validasiya / test & {sp(D['n_train'])} / {sp(D['n_val'])} / {sp(D['n_test'])} \\\\",
        f"Səviyyə həddi (təlim medianı) & {sp(round(D['tier_threshold_azn']))}~AZN \\\\",
        f"Premium payı (təlim/val./test) & {100 * ps['train']:.1f} / {100 * ps['val']:.1f} / {100 * ps['test']:.1f}\\,\\% \\\\",
        f"Median / orta qiymət & {sp(round(D['price_median']))} / {sp(round(D['price_mean']))}~AZN \\\\"]))

    # ---- Task A results
    cvA, rows = R["cv_taskA"], []
    for name, m in R["test_taskA"].items():
        cv = cvA.get(name)
        ci = f"[{m['rmse_azn_ci_low'] / 1e3:.0f}, {m['rmse_azn_ci_high'] / 1e3:.0f}]"
        rows.append(f"{esc(model_az(name))} & {m['rmse_log']:.3f} & {m['r2_log']:.3f} & {m['rmse_azn'] / 1e3:.0f} {ci} & "
                    f"{m['mae_azn'] / 1e3:.1f} & " + (pm(cv['rmse_log']) if cv else "--") + " \\\\")
    write("results_a", table("lccccc", "Model & RMSE$_{\\log}$ & $R^2_{\\log}$ & RMSE (min AZN) [95\\% EA] & MAE (min AZN) & CV RMSE$_{\\log}$", rows))

    # ---- Task B results
    cvB, rows = R["cv_taskB"], []
    for name, m in R["test_taskB"].items():
        cv = cvB.get(name)
        f1 = f"{m['f1']:.3f}" + (f" [{m['f1_ci_low']:.3f}, {m['f1_ci_high']:.3f}]" if "f1_ci_low" in m else "")
        rows.append(f"{esc(model_az(name))} & {m['accuracy']:.3f} & {m['precision']:.3f} & {m['recall']:.3f} & {f1} & {m['roc_auc']:.3f} & "
                    f"{m['pr_auc']:.3f} & " + (pm(cv['f1']) if cv else "--") + f" & {m['fit_s']:.2f} \\\\")
    write("results_b", table("lccccccc c", "Model & Dəq. & Presiz. & Resoll & F1 [95\\% EA] & ROC-AUC & PR-AUC & CV F1 & Təlim (s)", rows))

    # ---- agreement with sklearn by depth
    A = pd.read_csv(f"{RES}/agreement_by_depth.csv")
    inf = r"$\infty$"
    rows = [f"{inf if r.max_depth < 0 else int(r.max_depth)} & {100 * r.cls_pred_agree:.2f} & {int(r.cls_leaves_ours)}/{int(r.cls_leaves_sk)} & "
            f"{100 * r.reg_pred_agree:.2f} & {int(r.reg_leaves_ours)}/{int(r.reg_leaves_sk)} \\\\" for r in A.itertuples()]
    write("agreement", table("rcccc", " & \\multicolumn{2}{c}{B tapşırığı (Gini)} & \\multicolumn{2}{c}{A tapşırığı (MSE)} \\\\\n"
                             "max\\_depth & eyni proq. (\\%) & yarpaq biz/sk & eyni proq. (\\%) & yarpaq biz/sk", rows))

    # ---- stopping rules
    S = pd.read_csv(f"{RES}/tree_stopping_rules.csv")
    rows = [f"{esc(r.setting.replace('none (full tree)', 'yoxdur (tam ağac)'))} & {int(r.depth)} & {int(r.leaves)} & {r.val_f1:.3f} \\\\"
            for r in S.itertuples()]
    write("stopping", table("lrrr", "Qayda (Gini, B tapşırığı) & Dərinlik & Yarpaq & Val F1", rows))

    # ---- SVM lambda sweep
    L = pd.read_csv(f"{RES}/svm_lambda_sweep.csv")
    rows = [f"{r.lambda_:.0e} & {int(r.epochs)} & {r.margin_width:.3f} & {int(r.n_support):,} & {r.train_objective:.3f} & "
            f"{'bəli' if r.converged else 'xeyr'} & {r.val_f1:.3f} & {r.val_auc:.3f} \\\\" for r in L.itertuples()]
    write("svm_lambda", table("rrrrrrcc", "$\\lambda$ & Epox & Marja & \\#DV & $J$ & Yığ. & Val F1 & Val AUC", rows).replace(",", "\\,"))

    # ---- pruning
    P = R["pruning"]
    write("pruning", table("lrrr", "Ağac & Yarpaq (tam $\\to$ budanmış) & $\\alpha$ & Test",
                           [f"B: təsnifat & {sp(P['cls_leaves'][0])} $\\to$ {sp(P['cls_leaves'][1])} & ${P['cls_alpha']:.1e}$ & "
                            f"F1 {R['test_taskB']['Ours: pruned tree (CCP)']['f1']:.3f} \\\\",
                            f"A: reqressiya & {sp(P['reg_leaves'][0])} $\\to$ {sp(P['reg_leaves'][1])} & ${P['reg_alpha']:.1e}$ & "
                            f"RMSE$_{{\\log}}$ {R['test_taskA']['Ours: pruned tree (CCP)']['rmse_log']:.3f} \\\\"]))

    # ---- feature ablation (validation)
    if os.path.exists(f"{RES}/feature_ablation.csv"):
        F = pd.read_csv(f"{RES}/feature_ablation.csv")
        rows = [f"{esc(r.variant)} & {int(r.n_features)} & {r.val_rmse_log:.4f} & {r.val_r2_log:.4f} & {r.val_f1:.4f} \\\\" for r in F.itertuples()]
        write("ablation", table("lcccc", "Variant & Xüs. & Val RMSE$_{\\log}$ & Val $R^2_{\\log}$ & Val F1", rows))

    # ---- machine-dependent numbers as LaTeX macros
    T = pd.read_csv(f"{RES}/fit_time_scaling.csv").iloc[-1]
    B, A_ = R["test_taskB"], R["test_taskA"]
    rf = [k for k in B if "random forest" in k][0]
    sub = lambda pre: next(v["fit_s"] for k, v in B.items() if k.startswith(pre))
    macros = {"RuntimeMin": f"{R.get('runtime_minutes', 0):.0f}", "tTreeOurs": f"{T.ours_tree:.2f}", "tTreeSk": f"{T.sk_tree:.2f}",
              "tTreeRatio": f"{T.ours_tree / T.sk_tree:.1f}", "tPegOurs": f"{T.ours_pegasos:.2f}", "tSgd": f"{T.sk_sgd:.2f}",
              "tSvcSub": f"{sub('sklearn SVC'):.2f}", "tRffSub": f"{sub('Ours: RFF SVM'):.2f}",
              "tRffFull": f"{B['Ours: Pegasos + RFF (RBF) SVM']['fit_s']:.2f}", "tRfCls": f"{B[rf]['fit_s']:.0f}",
              "tRfReg": f"{A_[rf]['fit_s']:.0f}", "tPrune": f"{B['Ours: pruned tree (CCP)']['fit_s']:.1f}"}
    write("numbers", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    print(f"   [tables] written to {OUT}/")


if __name__ == "__main__":
    main()
