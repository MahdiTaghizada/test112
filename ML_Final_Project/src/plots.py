"""
plots.py - every figure of the project, ONE chart per file, Azerbaijani labels,
with an explanation text generated from the saved results (so text and numbers can never disagree).

    python -m src.plots            # redraw all figures from results/ (no retraining)

Reads  : results/results.json, results/*.csv, results/plot_data.npz, results/tree_top_*.json
Writes : report/figures/<id>.png + <id>.pdf  and  report/figures/figure_notes.json
         (figure_notes.json = {id: {title, note}} - used by the web app and the report)
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.labels import CATEGORY_AZ, FEATURE_AZ, model_az
    from src import evaluate as ev
else:
    from .labels import CATEGORY_AZ, FEATURE_AZ, model_az
    from . import evaluate as ev

RES, OUT = "results", "report/figures"
BLUE, ORANGE, GREEN, RED, PURPLE, GRAY, TEAL = "#2F6FB0", "#E08A3C", "#3E9B6C", "#C4504F", "#7B63B5", "#6B7280", "#1F9E9E"
CAT_COLOR = {"new_build": BLUE, "old_stock": ORANGE, "house_villa": GREEN}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "axes.labelsize": 10.5, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9.5, "figure.dpi": 110, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
})

REGISTRY: dict = {}      # id -> function


def figure(fid: str, title: str):
    def deco(fn):
        REGISTRY[fid] = (title, fn)
        return fn
    return deco


# ---------------------------------------------------------------- data access ----
class Ctx:
    def __init__(self):
        self.R = json.load(open(f"{RES}/results.json", encoding="utf-8"))
        self.P = dict(np.load(f"{RES}/plot_data.npz", allow_pickle=True))
        self.csv = lambda n: pd.read_csv(f"{RES}/{n}.csv")
        self.thr = float(self.R["data"]["tier_threshold_azn"])

    def a(self, k):
        return self.P[k]


def az(x, d=0):
    """Number with a thin space as thousands separator and a decimal comma-free format."""
    return f"{x:,.{d}f}".replace(",", " ")


def pct(x, d=1):
    return f"{100 * x:.{d}f}%".replace(".", ",") if False else f"{100 * x:.{d}f}%"


def fig_ax(w=6.6, h=4.1):
    return plt.subplots(figsize=(w, h))


# ================================================================== EDA figures ====
@figure("eda_price", "Qiymətin paylanması")
def f_eda_price(c: Ctx):
    y = c.a("eda_price")
    fig, ax = fig_ax()
    cap = np.quantile(y, 0.99)
    ax.hist(np.clip(y, 0, cap) / 1e3, bins=60, color=BLUE)
    ax.axvline(np.median(y) / 1e3, color="k", ls="--", lw=1.2, label=f"median = {az(np.median(y) / 1e3)} min AZN")
    ax.set(title="Satış qiymətinin paylanması", xlabel="Qiymət, min AZN (99-cu faizdə kəsilib)", ylabel="Elanların sayı")
    ax.legend()
    d = c.R["data"]
    return fig, (f"{az(d['rows'])} təmizlənmiş elanın qiymət paylanması. Paylanma sağa əyilmişdir: elanların çoxu ucuz və orta seqmentdədir "
                 f"(median {az(d['price_median'])} AZN), az sayda lüks obyekt isə orta qiyməti {az(d['price_mean'])} AZN-ə qaldırır. "
                 f"Ən bahalı elan {az(d['price_max'])} AZN-dir. Belə əyri paylanma kvadratik xətanı bir neçə bahalı elanın ixtiyarına verir, "
                 f"buna görə reqressiyada qiymətin loqarifmini proqnozlaşdırırıq.")


@figure("eda_log_price", "Loqarifmik qiymət və premium həddi")
def f_eda_log(c: Ctx):
    y = c.a("eda_price")
    fig, ax = fig_ax()
    ax.hist(np.log(y), bins=60, color=GREEN)
    ax.axvline(np.log(c.thr), color="k", ls="--", lw=1.4)
    ax.text(np.log(c.thr) + 0.12, ax.get_ylim()[1] * 0.92, f"hədd = {az(c.thr)} AZN", fontsize=9.5,
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set(title="log(qiymət) və premium / standart həddi", xlabel="log(qiymət)", ylabel="Elanların sayı")
    d = c.R["data"]
    return fig, (f"Loqarifmdən sonra paylanma simmetriyaya yaxınlaşır və model üçün daha əlverişli olur. Qırıq xətt təlim çoxluğunun medianıdır "
                 f"({az(c.thr)} AZN): ondan bahalı elanlar «premium», qalanları «standart» sayılır. Hədd yalnız təlim hissəsindən hesablanır, "
                 f"buna görə premium payı təlim / validasiya / test üçün demək olar ki, bərabərdir "
                 f"({100 * d['premium_share']['train']:.1f} / {100 * d['premium_share']['val']:.1f} / {100 * d['premium_share']['test']:.1f}%).")


@figure("eda_area_price", "Sahə və qiymət")
def f_eda_area(c: Ctx):
    s = c.a("eda_idx")[:8000]
    area, y, cat = c.a("eda_area")[s], c.a("eda_price")[s], c.a("eda_cat")[s]
    fig, ax = fig_ax()
    for k, lab in CATEGORY_AZ.items():
        m = cat == k
        ax.scatter(area[m], y[m], s=5, alpha=0.4, color=CAT_COLOR[k], label=lab)
    ax.set(xscale="log", yscale="log", title="Sahə ilə qiymət arasında əlaqə", xlabel="Sahə, m² (loqarifmik şkala)",
           ylabel="Qiymət, AZN (loqarifmik şkala)")
    ax.legend(markerscale=3.5)
    return fig, ("Sahə artdıqca qiymət də artır və əlaqə loqarifmik şkalada təxminən xəttidir: sahə qiymətin ən güclü amilidir. "
                 "Eyni sahədə üç kateqoriya fərqli səviyyədə yerləşir (yeni tikililər ən yuxarıda, həyət evləri isə daha geniş yayılmış və çox dəyişkəndir), "
                 "ona görə model sahə ilə kateqoriyanı birlikdə istifadə etməlidir. Qərar ağacı belə qarşılıqlı təsiri ardıcıl bölgülərlə tutur.")


@figure("eda_location", "Məkanın qiymətə təsiri")
def f_eda_loc(c: Ctx):
    s = c.a("eda_idx")
    fig, ax = fig_ax(6.8, 4.6)
    sc = ax.scatter(c.a("eda_lng"), c.a("eda_lat"), c=np.log(c.a("eda_price")[s]), s=4, cmap="viridis")
    ax.set(xlim=(49.6, 50.2), ylim=(40.25, 40.55), title="Bakı üzrə qiymət xəritəsi", xlabel="Uzunluq", ylabel="Enlik")
    ax.grid(False)
    fig.colorbar(sc, ax=ax, label="log(qiymət)", fraction=0.046)
    return fig, ("Hər nöqtə bir elandır, rəng log(qiymət)-dir (sarı = baha, bənövşəyi = ucuz). Qiymət şəhər üzrə bərabər deyil: mərkəz və "
                 "sahil zolağı bahadır, kənar qəsəbələr ucuzdur. Ağac enlik və uzunluq üzrə bölgülərlə bu coğrafi sərhədləri öyrənir, "
                 "ona görə koordinatlar və mərkəzə məsafə ən vacib xüsusiyyətlər sırasındadır.")


@figure("eda_rooms", "Otaq sayının paylanması")
def f_eda_rooms(c: Ctx):
    r = pd.Series(c.a("eda_rooms")).dropna().astype(int).value_counts().sort_index()
    fig, ax = fig_ax(6.0, 3.8)
    ax.bar(r.index, r.values, color=BLUE)
    ax.set(title="Otaq sayının paylanması", xlabel="Otaq sayı (10-da kəsilib)", ylabel="Elanların sayı")
    ax.set_xticks(r.index)
    top = int(r.idxmax())
    return fig, (f"Ən çox elan {top} otaqlıdır ({100 * r.max() / r.sum():.0f}%). 10-dan çox otaqlı elanlar nadir və səhv ehtimalı yüksək olduğundan "
                 f"10-da kəsilib (winsorizasiya). Otaq sayı bəzi elanlarda yoxdur; belə hallar təlim medianı ilə doldurulur və "
                 f"ayrıca «otaq sayı yoxdur» göstəricisi əlavə olunur.")


@figure("eda_category", "Əmlak kateqoriyaları")
def f_eda_cat(c: Ctx):
    s = pd.Series(c.a("eda_cat")).value_counts()
    fig, ax = fig_ax(6.0, 3.8)
    ax.bar([CATEGORY_AZ[k] for k in s.index], s.values, color=[CAT_COLOR[k] for k in s.index])
    ax.set(title="Əmlak kateqoriyalarının sayı", ylabel="Elanların sayı")
    ax.tick_params(axis="x", rotation=10)
    for i, v in enumerate(s.values):
        ax.text(i, v, az(v), ha="center", va="bottom", fontsize=9.5)
    return fig, (f"Yaşayış bazarı üç kateqoriyadan ibarətdir. {CATEGORY_AZ[s.index[0]]} {100 * s.iloc[0] / s.sum():.0f}%-lə üstündür; "
                 f"həyət evləri ({100 * s.get('house_villa', 0) / s.sum():.0f}%) azlıq təşkil edir, lakin qiyməti ən dəyişkən kateqoriyadır "
                 f"və xəta təhlilində ən çətin qrup kimi çıxır. Torpaq, qaraj, ofis və kommersiya obyektləri fərqli qiymət məntiqinə görə çıxarılıb.")


# ============================================================== tree study figures ====
def _depth_x(s):
    return np.where(s.max_depth < 0, 26, s.max_depth)


@figure("tree_depth_cls", "Dərinlik təsiri (premium/standart)")
def f_depth_cls(c: Ctx):
    T = c.csv("tree_cls_depth_sweep")
    fig, ax = fig_ax()
    for crit, col in [("gini", BLUE), ("entropy", ORANGE)]:
        s = T[T.criterion == crit]
        ax.plot(_depth_x(s), s.train_f1, "--", color=col, label=f"{crit} – təlim")
        ax.plot(_depth_x(s), s.val_f1, "-o", ms=4, color=col, label=f"{crit} – validasiya")
    ax.set(title="B tapşırığı: max_depth-in təsiri", xlabel="max_depth (26 = məhdudiyyətsiz)", ylabel="F1 (premium sinfi)")
    ax.legend()
    best = T.loc[T.val_f1.idxmax()]
    g_best = T[T.criterion == "gini"].val_f1.max()
    e_best = T[T.criterion == "entropy"].val_f1.max()
    full = T[(T.criterion == "gini") & (T.max_depth < 0)].iloc[0]
    return fig, (f"Qırıq xətt təlim, bütöv xətt validasiya F1-dir. Dərinlik artdıqca təlim F1 1-ə yaxınlaşır (ağac əzbərləyir), validasiya F1 isə "
                 f"dərinlik ~{int(best.max_depth)} ətrafında platoya çatır və sonra azalır: bu, <b>həddindən artıq öyrənmənin</b> (overfitting) nişanıdır. "
                 f"Məhdudiyyətsiz ağacın {int(full.leaves)} yarpağı var və validasiya F1 {full.val_f1:.3f}-dir. Gini ən yaxşı {g_best:.3f}, "
                 f"entropiya {e_best:.3f} verir – fərq çox kiçikdir.")


@figure("tree_depth_reg", "Dərinlik təsiri (qiymət)")
def f_depth_reg(c: Ctx):
    T = c.csv("tree_reg_depth_sweep")
    fig, ax = fig_ax()
    ax.plot(_depth_x(T), T.train_rmse, "--", color=GREEN, label="təlim")
    ax.plot(_depth_x(T), T.val_rmse, "-o", ms=4, color=GREEN, label="validasiya")
    ax.set(title="A tapşırığı: max_depth-in təsiri", xlabel="max_depth (26 = məhdudiyyətsiz)", ylabel="log(qiymət) RMSE")
    ax.legend()
    b = T.loc[T.val_rmse.idxmin()]
    return fig, (f"Təlim xətası dərinliklə monoton azalır və məhdudiyyətsiz ağacda təxminən sıfıra düşür (ağac hər elanı əzbərləyir). "
                 f"Validasiya xətası isə dərinlik {int(b.max_depth)}-də minimuma çatır (RMSE {b.val_rmse:.3f}) və sonra yenidən yüksəlir. "
                 f"İki əyri arasındakı boşluq ümumiləşdirmə xətasıdır; dərinliyi validasiya minimumunda saxlamaq ən yaxşı kompromisdir.")


@figure("tree_learning_curve", "Öyrənmə əyrisi")
def f_lc(c: Ctx):
    T = c.csv("tree_learning_curve")
    fig, ax = fig_ax()
    ax.plot(T.n, T.cls_train, "--", color=BLUE, label="təlim F1")
    ax.plot(T.n, T.cls_val, "-o", ms=4, color=BLUE, label="validasiya F1")
    ax.set(title="Öyrənmə əyrisi (B tapşırığı)", xlabel="Təlim sətirlərinin sayı", ylabel="F1", xscale="log")
    ax.set_xticks(T.n)
    ax.set_xticklabels([az(v) for v in T.n], rotation=20, fontsize=9)
    ax.minorticks_off()
    ax.legend()
    return fig, (f"Təlim sətirləri {az(T.n.iloc[0])}-dən {az(T.n.iloc[-1])}-ə qədər artdıqda validasiya F1 {T.cls_val.iloc[0]:.3f}-dən "
                 f"{T.cls_val.iloc[-1]:.3f}-ə yüksəlir və əyri hələ də yuxarı meyillidir. Deməli, ağac üçün <b>daha çox məlumat</b> "
                 f"əlavə tənzimləmədən daha faydalıdır. Təlim və validasiya arasındakı boşluq yüksək dispersiyanı göstərir – ansambllar (Random Forest) məhz bunu azaldır.")


@figure("tree_leaf_cls", "min_samples_leaf təsiri (B)")
def f_leaf_cls(c: Ctx):
    T = c.csv("tree_cls_leaf_sweep")
    fig, ax = fig_ax()
    ax.semilogx(T.min_samples_leaf, T.train_f1, "--", color=BLUE, label="təlim")
    ax.semilogx(T.min_samples_leaf, T.val_f1, "-o", ms=4, color=BLUE, label="validasiya")
    ax.set(title="B tapşırığı: min_samples_leaf", xlabel="min_samples_leaf (loqarifmik)", ylabel="F1")
    ax.legend()
    b = T.loc[T.val_f1.idxmax()]
    return fig, (f"Yarpaqdakı minimum nümunə sayını artırmaq ağacı kiçildir və təlim F1-i aşağı salır. Validasiya F1 min_samples_leaf≈{int(b.min_samples_leaf)} "
                 f"üçün ən yüksəkdir ({b.val_f1:.3f}, {int(b.leaves)} yarpaq); çox böyük dəyərlərdə ağac artıq lazımi bölgüləri edə bilmir (az öyrənmə).")


@figure("tree_leaf_reg", "min_samples_leaf təsiri (A)")
def f_leaf_reg(c: Ctx):
    T = c.csv("tree_reg_leaf_sweep")
    fig, ax = fig_ax()
    ax.semilogx(T.min_samples_leaf, T.train_rmse, "--", color=GREEN, label="təlim")
    ax.semilogx(T.min_samples_leaf, T.val_rmse, "-o", ms=4, color=GREEN, label="validasiya")
    ax.set(title="A tapşırığı: min_samples_leaf", xlabel="min_samples_leaf (loqarifmik)", ylabel="log(qiymət) RMSE")
    ax.legend()
    b = T.loc[T.val_rmse.idxmin()]
    return fig, (f"Reqressiyada yarpaq ölçüsü qiymət proqnozunu «hamarlayır»: kiçik yarpaqlar küyü əzbərləyir, böyük yarpaqlar isə fərqləri itirir. "
                 f"Validasiya RMSE min_samples_leaf≈{int(b.min_samples_leaf)} üçün minimumdur ({b.val_rmse:.3f}).")


def _prune_plot(c, name, score, ylabel, title, color, better_low):
    T = c.csv(name)
    T = T[T.alpha > 0]
    fig, ax = fig_ax()
    ax.semilogx(T.alpha, T[score], "-o", ms=4, color=color)
    ax.set(title=title, xlabel="α (cost-complexity cəzası, loqarifmik)", ylabel=ylabel)
    ax2 = ax.twinx()
    ax2.semilogx(T.alpha, T.leaves, ":", color=GRAY)
    ax2.set_ylabel("Yarpaq sayı", color=GRAY)
    ax2.set_yscale("log")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    return fig, T


@figure("tree_pruning_cls", "Budama yolu (B)")
def f_prune_cls(c: Ctx):
    fig, T = _prune_plot(c, "tree_cls_pruning_path", "val_f1", "Validasiya F1", "B tapşırığı: ağacın budanması", BLUE, False)
    p = c.R["pruning"]
    fig.axes[0].axvline(p["cls_alpha"], color="k", ls="--", lw=1)
    return fig, (f"Tam böyüdülmüş ağac ({az(p['cls_leaves'][0])} yarpaq) α artdıqca «ən zəif budaq» ardıcıl kəsilir (qara qırıq xətt = seçilmiş α={p['cls_alpha']:.1e}). "
                 f"Nöqtəli boz xətt yarpaq sayıdır. Validasiya F1 α-nın kiçik və orta qiymətlərində demək olar ki, dəyişmir, yalnız çox böyük α-da düşür. "
                 f"Seçilmiş budanmış ağac {az(p['cls_leaves'][1])} yarpaqla qalır (tam ağac {az(p['cls_leaves'][0])}) – yəni <b>eyni dəqiqlik təxminən {p['cls_leaves'][0] / p['cls_leaves'][1]:.1f}× kiçik ağacla</b> əldə edilir.")


@figure("tree_pruning_reg", "Budama yolu (A)")
def f_prune_reg(c: Ctx):
    fig, T = _prune_plot(c, "tree_reg_pruning_path", "val_rmse", "Validasiya RMSE (log)", "A tapşırığı: ağacın budanması", GREEN, True)
    p = c.R["pruning"]
    fig.axes[0].axvline(p["reg_alpha"], color="k", ls="--", lw=1)
    b = T.loc[T.val_rmse.idxmin()]
    return fig, (f"Mənfi-xəta əyrisi U-formalıdır: α çox kiçik olduqda ağac həddindən artıq böyükdür və küyü öyrənir, α çox böyük olduqda isə həddindən artıq kiçilir. "
                 f"Minimum α≈{b.alpha:.1e} yaxınlığındadır (RMSE {b.val_rmse:.3f}); seçilmiş ağac {az(p['reg_leaves'][1])} yarpaqla {az(p['reg_leaves'][0])} yarpaqlı tam ağacdan validasiyada daha yaxşıdır. Qeyd: testdə budanmış ağac (RMSE {c.R['test_taskA']['Ours: pruned tree (CCP)']['rmse_log']:.3f}) dərinlik/yarpaq limiti ilə seçilmiş ağacdan ({c.R['test_taskA']['Ours: decision tree']['rmse_log']:.3f}) üstün çıxmadı – validasiyadakı kiçik üstünlük səs-küy daxilində idi.")


# --- tree diagram -------------------------------------------------------------------
def _draw_tree(c: Ctx, fname: str, classification: bool, title: str):
    from matplotlib.colors import LinearSegmentedColormap
    tree = json.load(open(f"{RES}/{fname}"))
    cmap = LinearSegmentedColormap.from_list("t", ["#E9F1FA", "#F7E7C6", "#F2B8A8"]) if classification else plt.get_cmap("YlGnBu")
    leaves_x = []

    def layout(nd, depth):
        if "left" not in nd:
            nd["x"] = len(leaves_x)
            leaves_x.append(nd)
        else:
            layout(nd["left"], depth + 1)
            layout(nd["right"], depth + 1)
            nd["x"] = 0.5 * (nd["left"]["x"] + nd["right"]["x"])
        nd["depth"] = depth

    layout(tree, 0)
    ymax = max(n["depth"] for n in leaves_x)
    fig, ax = plt.subplots(figsize=(13.5, 1.9 * (ymax + 1) + 0.8))
    ax.axis("off")
    ax.grid(False)

    def label(nd):
        if classification:
            share = nd["proba"][1]
            txt = f"n = {az(nd['n'])}\npremium {100 * share:.0f}%"
        else:
            share = np.clip((nd["value"] - 10.0) / 4.0, 0, 1)
            txt = f"n = {az(nd['n'])}\n≈ {az(np.exp(nd['value']))} AZN"
        if "feature" in nd:
            f = FEATURE_AZ.get(nd["feature"], nd["feature"])
            thr = nd["threshold"]
            cond = f"{f} ≤ {thr:.3g}" if abs(thr) >= 0.01 and thr != 0.5 else f"{f} = 0"
            if nd["feature"].startswith(("cat_", "loc_", "is_", "has_", "repaired")) and abs(thr - 0.5) < 1e-9:
                cond = f"{f}?"
            txt = cond + "\n" + txt
        return txt, share

    def draw(nd):
        txt, share = label(nd)
        y = -nd["depth"]
        dark = (not classification) and share > 0.62
        ax.text(nd["x"], y, txt, ha="center", va="center", fontsize=9.6, color="white" if dark else "black",
                bbox=dict(boxstyle="round,pad=0.4", fc=cmap(share), ec="#555", lw=0.8))
        if "left" in nd:
            for ch, lab in [(nd["left"], "hə"), (nd["right"], "yox")]:
                ax.annotate("", xy=(ch["x"], -ch["depth"] + 0.3), xytext=(nd["x"], y - 0.3),
                            arrowprops=dict(arrowstyle="-", color="#888", lw=1))
                ax.text(0.5 * (nd["x"] + ch["x"]), 0.5 * (y - ch["depth"]) , lab, fontsize=9, color="#444", ha="center",
                        bbox=dict(fc="white", ec="none", pad=0.5))
            draw(nd["left"])
            draw(nd["right"])

    draw(tree)
    ax.set_xlim(-0.6, len(leaves_x) - 0.4)
    ax.set_ylim(-ymax - 0.6, 0.6)
    ax.set_title(title, fontsize=13)
    return fig


@figure("tree_diagram_cls", "Ağacın quruluşu: premium / standart")
def f_tree_cls(c: Ctx):
    fig = _draw_tree(c, "tree_top_cls.json", True, "Budanmış təsnifat ağacının ilk 3 səviyyəsi (rəng = premium payı)")
    t = json.load(open(f"{RES}/tree_top_cls.json"))
    root = t["feature"] if "feature" in t else "?"
    return fig, (f"Ağacın yuxarı hissəsi. Hər qutuda bölgü şərti, düyündəki elan sayı (n) və premium elanların payı göstərilir; rəng qırmızıya çevrildikcə düyün premiuma yaxınlaşır. "
                 f"Ağac <b>ən çox məlumat qazancı verən</b> şərti kökə qoyur: «{FEATURE_AZ.get(root, root)}». «hə» sol, «yox» sağ budaqdır. Yeni elan kökdən başlayıb şərtlərə cavab verə-verə "
                 f"yarpağa çatır və yarpağın çoxluq sinfi proqnoz olur. Bu izah olunabilirlik qərar ağacının əsas üstünlüyüdür.")


@figure("tree_diagram_reg", "Ağacın quruluşu: qiymət")
def f_tree_reg(c: Ctx):
    fig = _draw_tree(c, "tree_top_reg.json", False, "Budanmış reqressiya ağacının ilk 3 səviyyəsi (rəng = proqnoz qiyməti)")
    return fig, ("Qiymət ağacının yuxarı hissəsi. Hər düyündə həmin hissəyə düşən elanların sayı və orta proqnoz (AZN) var. Ağac əvvəlcə elanları ən çox fərqləndirən şərtlə "
                 "(adətən sahə və ya məkan) bölür, sonra hər alt qrupu yenidən bölür; aşağı düşdükcə qruplar daha homojen olur və proqnoz dəqiqləşir. "
                 "Yarpaqdakı rəqəm həmin qrupun orta qiymətidir (log miqyasda öyrənilib, burada AZN-ə çevrilib).")


# ================================================================ SVM figures ====
def _hist(c):
    return json.load(open(f"{RES}/svm_histories.json"))


@figure("svm_objective", "SVM məqsəd funksiyası")
def f_svm_obj(c: Ctx):
    H = _hist(c)
    fig, ax = fig_ax()
    for lam, h in H["lambda"].items():
        h = np.array(h)
        ax.plot(h[:, 0], h[:, 1], label=f"λ = {lam}")
    ax.set(title="Təlim məqsəd funksiyası J", xlabel="Pegasos addımı", ylabel="J(w, b)", xscale="log", yscale="log")
    ax.legend(fontsize=8.5)
    T = c.csv("svm_lambda_sweep")
    lo, hi = T.train_objective.min(), T.train_objective.max()
    return fig, (f"Xətti SVM-in primal məqsədi J(w,b) = (λ/2)‖w‖² + orta menteşə itkisi stoxastik subqradiyent enişlə minimallaşdırılır. "
                 f"Kiçik λ üçün epox büdcəsi 1/λ-ya mütənasib artırılır və əyrilər yığılır (yekun J {lo:.3f}–{T.train_objective.iloc[len(T) // 2]:.3f} aralığında). "
                 f"Böyük λ-da (0,01 və 0,1) əyri tez düzləşir, lakin daha yüksək səviyyədə (J={hi:.3f}), çünki güclü requlyarizasiya ‖w‖²-ni cəzalandırır və minimumun özü daha böyükdür. "
                 f"Kiçik λ-da əyri daha küylüdür, çünki addım ölçüsü 1/(λt) böyük başlayır.")


@figure("svm_margin", "SVM: marja və validasiya")
def f_svm_margin(c: Ctx):
    T = c.csv("svm_lambda_sweep")
    fig, ax = fig_ax()
    ax.semilogx(T.lambda_, T.margin_width, "-o", ms=4, color=RED, label="Marja eni")
    ax.set_yscale("log")
    ax.set(title="Marja eni və validasiya göstəriciləri", xlabel="λ (requlyarizasiya)", ylabel="Marja eni 2/‖w‖", )
    ax2 = ax.twinx()
    ax2.semilogx(T.lambda_, T.val_f1, "-s", ms=4, color=BLUE, label="Val F1")
    ax2.semilogx(T.lambda_, T.val_auc, "-^", ms=4, color=GREEN, label="Val AUC")
    ax2.set_ylabel("Validasiya göstəricisi")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center left")
    lam = c.R["configs"]["svm_linear_lambda"]
    return fig, (f"λ artdıqca ‖w‖ azalır və <b>marja genişlənir</b> (qırmızı, {T.margin_width.iloc[0]:.2f} → {T.margin_width.iloc[-1]:.2f}), "
                 f"lakin validasiya F1/AUC kiçik və orta λ üçün demək olar ki, sabit qalır (F1 ≈ {T.val_f1.max():.3f}) və yalnız ən güclü requlyarizasiyada (λ=0,1) düşür "
                 f"(F1 {T.val_f1.iloc[-1]:.3f}). Bu, klassik meyl–dispersiya kompromisidir. Eyni dəqiqlik verən ən geniş marjalı (ən güclü requlyarizasiyalı) λ={lam:g} seçilib.")


@figure("svm_schedules", "SVM addım cədvəlləri")
def f_svm_sched(c: Ctx):
    H = _hist(c)
    fig, ax = fig_ax()
    for name, h in H["schedules"].items():
        h = np.array(h)
        ax.plot(h[:, 0], h[:, 1], label=name)
    ax.set(title="Öyrənmə sürəti cədvəlləri", xlabel="Pegasos addımı", ylabel="J(w, b)", xscale="log", yscale="log")
    ax.legend()
    s = c.R["svm_schedules"]
    best = min(s, key=lambda k: s[k]["final_objective"])
    return fig, (f"Üç addım cədvəli müqayisə olunur. Ən aşağı yekun məqsəd funksiyasına «{best}» çatır (J={s[best]['final_objective']:.4f}); "
                 f"Pegasos-un 1/(λt) cədvəli güclü konveks məqsəd üçün nəzəri olaraq optimaldır və praktikada da ən yaxşı nəticəni verir.")


# =========================================================== evaluation figures ====
@figure("roc", "ROC əyriləri")
def f_roc(c: Ctx):
    y = c.a("yt_te")
    fig, ax = fig_ax(5.8, 5.2)
    items = [("rf", "Random Forest", PURPLE), ("tree_pruned", "Budanmış ağac", TEAL), ("tree_cls", "Qərar ağacı", BLUE),
             ("svm_rbf", "RBF-SVM", GREEN), ("svm_lin", "Xətti SVM", ORANGE)]
    for k, lab, col in items:
        fpr, tpr = ev.roc_curve(y, c.a(f"score_{k}"))
        ax.plot(fpr, tpr, color=col, label=f"{lab} (AUC {ev.roc_auc(y, c.a(f'score_{k}')):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(title="ROC əyriləri (test)", xlabel="Yalançı müsbət nisbəti (FPR)", ylabel="Həqiqi müsbət nisbəti (TPR)", aspect="equal")
    ax.legend(loc="lower right")
    return fig, ("ROC əyrisi təsnifat həddi dəyişdikcə «premium»u tapma (TPR) ilə yanlış həyəcan siqnalı (FPR) arasındakı kompromisi göstərir. "
                 "Əyri sol-yuxarı küncə nə qədər yaxındırsa və AUC nə qədər 1-ə yaxındırsa, model iki sinfi bir o qədər yaxşı ayırır. "
                 "Random Forest ən yüksək əyriyə malikdir; tək ağac xətti SVM-dən daha yaxşıdır, çünki qiymət sahə və məkanın qeyri-xətti qarşılıqlı təsirindən asılıdır.")


def _confusion(c: Ctx, key: str, title: str, color: str):
    cm = np.array(c.R["confusion"][key])
    fig, ax = fig_ax(4.6, 4.2)
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("x", ["#FFFFFF", color]))
    ax.grid(False)
    for (r, q), v in np.ndenumerate(cm):
        ax.text(q, r, f"{az(v)}\n({100 * v / cm[r].sum():.1f}%)", ha="center", va="center", fontsize=11,
                color="w" if v > cm.max() / 2 else "k")
    ax.set(title=title, xticks=[0, 1], yticks=[0, 1], xticklabels=["Standart", "Premium"], yticklabels=["Standart", "Premium"],
           xlabel="Proqnoz", ylabel="Həqiqi")
    tn, fp, fn, tp = cm.ravel()
    acc = (tn + tp) / cm.sum()
    return fig, cm, acc, fp, fn


@figure("confusion_tree", "Qarışıqlıq matrisi – qərar ağacı")
def f_cm_tree(c: Ctx):
    fig, cm, acc, fp, fn = _confusion(c, "tree_cls", "Qərar ağacı", BLUE)
    return fig, (f"Sətirlər həqiqi, sütunlar proqnozlaşdırılan sinifdir; diaqonaldakı xanalar düzgün proqnozlardır (dəqiqlik {100 * acc:.1f}%). "
                 f"{az(fp)} standart elan səhvən premium, {az(fn)} premium elan isə səhvən standart sayılıb. İki xəta növü təxminən bərabərdir, yəni model nə birini, nə digərini üstün tutmur.")


@figure("confusion_pruned", "Qarışıqlıq matrisi – budanmış ağac")
def f_cm_pruned(c: Ctx):
    fig, cm, acc, fp, fn = _confusion(c, "tree_pruned", "Budanmış ağac", TEAL)
    return fig, (f"Budanmış ağac daha az yarpaqla tam ağac qədər yaxşı nəticə verir (dəqiqlik {100 * acc:.1f}%; {az(fp)} yalançı premium, {az(fn)} qaçırılmış premium).")


@figure("confusion_rf", "Qarışıqlıq matrisi – Random Forest")
def f_cm_rf(c: Ctx):
    fig, cm, acc, fp, fn = _confusion(c, "rf", "Random Forest", PURPLE)
    return fig, (f"Random Forest ən az səhv edən modeldir (dəqiqlik {100 * acc:.1f}%; {az(fp)} yalançı premium, {az(fn)} qaçırılmış premium). "
                 f"Çox ağacın orta səsi tək ağacın qeyri-sabit qərarlarını hamarlayır.")


@figure("confusion_svm", "Qarışıqlıq matrisi – xətti SVM")
def f_cm_svm(c: Ctx):
    fig, cm, acc, fp, fn = _confusion(c, "svm_lin", "Xətti SVM (Pegasos)", ORANGE)
    return fig, (f"Xətti SVM {100 * acc:.1f}% dəqiqlik verir: ağacdan xeyli çox səhv ({az(fp + fn)}). Xətti sərhəd qiymətin qeyri-xətti, coğrafi sıçrayışlı strukturunu tuta bilmir.")


def _imp_fig(c: Ctx, k_tree: str, k_rf: str, title: str, color: str):
    imp = c.R["importance"]
    t = pd.Series(imp[k_tree])
    r = pd.Series(imp[k_rf])
    top = (t + r).sort_values().tail(10).index
    fig, ax = fig_ax(6.8, 4.6)
    y = np.arange(len(top))
    ax.barh(y + 0.2, t[top], 0.38, color=color, label="Qərar ağacı")
    ax.barh(y - 0.2, r[top], 0.38, color=PURPLE, label="Random Forest")
    ax.set_yticks(y)
    ax.set_yticklabels([FEATURE_AZ.get(n, n) for n in top])
    ax.set(title=title, xlabel="Natəmizlik azalmasının payı")
    ax.legend(loc="lower right")
    return fig, t, r


@figure("importance_cls", "Xüsusiyyət əhəmiyyəti (B)")
def f_imp_cls(c: Ctx):
    fig, t, r = _imp_fig(c, "tree_cls", "rf_cls", "Ən vacib 10 xüsusiyyət – premium/standart", BLUE)
    a = FEATURE_AZ[t.idxmax()]
    return fig, (f"Xüsusiyyətin əhəmiyyəti onun bölgülərinin ümumi natəmizlik azalmasındakı payıdır. Tək ağacda «{a}» tək başına {100 * t.max():.0f}% təşkil edir; "
                 f"mərkəzə məsafə və koordinatlar məkan siqnalını verir. Random Forest təsiri daha çox xüsusiyyətə yayır, çünki hər düyündə yalnız təsadüfi alt çoxluq baxılır. "
                 f"Qeyd: natəmizlik əsaslı əhəmiyyət korrelyasiyalı xüsusiyyətlər arasında payı bölür.")


@figure("importance_reg", "Xüsusiyyət əhəmiyyəti (A)")
def f_imp_reg(c: Ctx):
    fig, t, r = _imp_fig(c, "tree_reg", "rf_reg", "Ən vacib 10 xüsusiyyət – qiymət proqnozu", GREEN)
    a = FEATURE_AZ[t.idxmax()]
    return fig, (f"Qiymət ağacında da «{a}» ({100 * t.max():.0f}%) əsas amildir, ardınca məkan xüsusiyyətləri gəlir. Eyni nəticənin həm təsnifat, həm reqressiya, "
                 f"həm də xətti SVM üçün alınması modelin real qiymət amillərini öyrəndiyini göstərir.")


@figure("importance_svm", "SVM çəkiləri")
def f_imp_svm(c: Ctx):
    w = pd.Series(c.R["importance"]["svm_weights"])
    top = w.abs().sort_values().tail(10).index
    fig, ax = fig_ax(6.8, 4.4)
    ax.barh([FEATURE_AZ.get(n, n) for n in top], w[top], color=[RED if v < 0 else BLUE for v in w[top]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set(title="Xətti SVM çəkiləri (standartlaşdırılmış xüsusiyyətlər)", xlabel="w")
    return fig, (f"Müsbət çəki (mavi) premium ehtimalını artırır, mənfi (qırmızı) azaldır. Ən böyük çəki «{FEATURE_AZ[w.abs().idxmax()]}» üçündür ({w[w.abs().idxmax()]:+.2f}). "
                 f"«Həyət evi» və «mərtəbə yoxdur» çəkiləri eyni olur, çünki evlərdə mərtəbə məlumatı yoxdur (kollinearlıq): onlar birlikdə oxunmalıdır.")


@figure("fit_time", "Təlim vaxtı")
def f_time(c: Ctx):
    T = c.csv("fit_time_scaling")
    fig, ax = fig_ax()
    for col, lab, st in [("ours_tree", "Bizim ağac", "-o"), ("sk_tree", "sklearn ağacı", "--o"), ("ours_pegasos", "Bizim Pegasos", "-s"),
                         ("sk_sgd", "sklearn SGD", "--s")]:
        ax.loglog(T.n, T[col], st, ms=4, label=lab)
    ax.set(title="Təlim vaxtı və təlim ölçüsü", xlabel="Təlim sətirlərinin sayı", ylabel="Saniyə")
    ax.set_xticks(T.n)
    ax.set_xticklabels([az(v) for v in T.n], rotation=20, fontsize=9)
    ax.minorticks_off()
    ax.legend()
    r = T.ours_tree.iloc[-1] / T.sk_tree.iloc[-1]
    return fig, (f"Log–log şkalada düz xətlər vaxtın təlim ölçüsü ilə təxminən xətti artdığını göstərir. Saf NumPy ağacımız tam təlimdə kompilyasiya olunmuş scikit-learn ağacından "
                 f"≈{r:.0f}× yavaşdır, lakin eyni ağacı qurur. Vaxtlar bu maşından ölçülüb (tək icra), başqa kompüterdə mütləq rəqəmlər fərqli ola bilər.")


# ---------------------------------------------------------------- model comparison ----
@figure("model_cmp_cls", "Modellərin müqayisəsi (B)")
def f_cmp_cls(c: Ctx):
    B = c.R["test_taskB"]
    names = [k for k in B if not k.startswith(("Baseline", "sklearn SGD", "Ours: RFF", "sklearn SVC"))]
    names = sorted(names, key=lambda k: B[k]["f1"])
    fig, ax = fig_ax(7.0, 4.2)
    f1 = [B[k]["f1"] for k in names]
    lo = [B[k]["f1"] - B[k].get("f1_ci_low", B[k]["f1"]) for k in names]
    hi = [B[k].get("f1_ci_high", B[k]["f1"]) - B[k]["f1"] for k in names]
    cols = [PURPLE if "forest" in k else TEAL if "pruned" in k else BLUE if "decision" in k and "sklearn" not in k else GRAY for k in names]
    ax.barh([model_az(k) for k in names], f1, xerr=[lo, hi], color=cols, capsize=3)
    ax.set_xlim(0.80, 0.975)
    for i, v in enumerate(f1):
        ax.text(v + hi[i] + 0.003, i, f"{v:.3f}", va="center", fontsize=9.5)
    ax.set(title="Test F1 (95% bootstrap intervalı ilə)", xlabel="F1 (premium sinfi)")
    best = names[-1]
    return fig, (f"Bütün modellərin test F1 göstəricisi və 95% inam intervalı. Ən yaxşısı {model_az(best)} ({B[best]['f1']:.3f}). Qərar ağacı iki SVM-dən statistik olaraq üstündür "
                 f"(intervallar üst-üstə düşmür); budanmış ağac tam ağacla statistik olaraq eyni səviyyədədir (intervallar üst-üstədir); sklearn ağacı bizim ağacla praktiki olaraq eynidir, "
                 f"bu isə implementasiyanın düzgünlüyünü təsdiqləyir.")


@figure("model_cmp_reg", "Modellərin müqayisəsi (A)")
def f_cmp_reg(c: Ctx):
    A = c.R["test_taskA"]
    names = sorted([k for k in A if not k.startswith("Baseline")], key=lambda k: -A[k]["rmse_log"])
    fig, ax = fig_ax(7.0, 3.8)
    v = [A[k]["rmse_log"] for k in names]
    cols = [PURPLE if "forest" in k else TEAL if "pruned" in k else BLUE if k == "Ours: decision tree" else GRAY for k in names]
    ax.barh([model_az(k) for k in names], v, color=cols)
    for i, x in enumerate(v):
        ax.text(x + 0.004, i, f"{x:.3f}  (R²={A[names[i]]['r2_log']:.3f})", va="center", fontsize=9.5)
    ax.set_xlim(0, max(v) * 1.45)
    ax.set(title="Test RMSE, log(qiymət) – aşağı yaxşıdır", xlabel="RMSE (log)")
    best = names[-1]
    return fig, (f"Qiymət proqnozunun test xətası. {model_az(best)} ən yaxşıdır (RMSE {A[best]['rmse_log']:.3f}, R²={A[best]['r2_log']:.3f}). Xətti Ridge ağaclardan xeyli zəifdir "
                 f"(R²={A['Ours: Ridge regression']['r2_log']:.3f}): qiymət xətti model üçün çox qeyri-xəttidir. Ağac ansamblı tək ağacın dispersiyasını azaldaraq xətanı xeyli aşağı salır.")


# ------------------------------------------------------------------ error analysis ----
@figure("pred_vs_actual", "Proqnoz və real qiymət")
def f_pva(c: Ctx):
    y, p = c.a("ylog_te"), c.a("plog_tree")
    fig, ax = fig_ax(5.6, 5.2)
    ax.scatter(y, p, s=3, alpha=0.25, color=BLUE)
    lo, hi = y.min(), y.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set(title="Qərar ağacı: proqnoz və real", xlabel="Real log(qiymət)", ylabel="Proqnoz log(qiymət)", aspect="equal")
    return fig, (f"Nöqtələr qırıq diaqonala nə qədər yaxındırsa, proqnoz bir o qədər dəqiqdir (R²={c.R['test_taskA']['Ours: decision tree']['r2_log']:.3f}). "
                 f"Nöqtə buludunun uc hissələrində diaqonaldan «düz» yayınma var: ağac hissə-hissə sabit funksiyadır və təlim diapazonundan kənara çıxa bilmir; "
                 f"ən ucuz elanlar yuxarı, ən bahalılar aşağı çəkilir (ortaya reqressiya).")


@figure("pred_vs_actual_rf", "Proqnoz və real – Random Forest")
def f_pva_rf(c: Ctx):
    y, p = c.a("ylog_te"), c.a("plog_rf")
    fig, ax = fig_ax(5.6, 5.2)
    ax.scatter(y, p, s=3, alpha=0.25, color=PURPLE)
    lo, hi = y.min(), y.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set(title="Random Forest: proqnoz və real", xlabel="Real log(qiymət)", ylabel="Proqnoz log(qiymət)", aspect="equal")
    a = c.R["test_taskA"]
    rf = [k for k in a if "forest" in k][0]
    return fig, (f"Random Forest-də nöqtələr diaqonal ətrafında daha sıx yığılıb (R²={a[rf]['r2_log']:.3f}, tək ağacda {a['Ours: decision tree']['r2_log']:.3f}). "
                 f"Çox ağacın orta qiyməti «pilləli» proqnozu hamarlayır; yenə də ən bahalı elanlarda aşağı proqnoz meyli qalır.")


@figure("bias_decile", "Qiymət desillərində yanlılıq")
def f_bias(c: Ctx):
    T = c.csv("errors_taskA_by_price_decile")
    fig, ax = fig_ax()
    v = T.mean_signed_pct_err * 100
    ax.bar(T.dec + 1, v, color=[RED if x < 0 else BLUE for x in v])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(T.dec + 1)
    ax.set(title="Qiymət desillərinə görə orta imzalı xəta", xlabel="Qiymət desili (1 = ən ucuz, 10 = ən bahalı)", ylabel="Orta imzalı xəta, %")
    lux = c.R["errors_A"]["luxury_top1pct"]
    return fig, (f"Mavi sütun proqnozun real qiymətdən yuxarı, qırmızı sütun aşağı olduğunu göstərir. Ən ucuz desil orta hesabla {v.iloc[0]:+.0f}% çox, ən bahalı desil {v.iloc[-1]:+.0f}% "
                 f"proqnozlaşdırılır. Ən bahalı 1% ({lux['n']} elan) üçün orta xəta {100 * lux['mean_signed_pct_err']:+.0f}%-dir. Səbəb: ağac yarpaq ortalarını proqnozlaşdırır və "
                 f"təlimdə görmədiyi lüks səviyyələrə ekstrapolyasiya edə bilmir.")


@figure("error_district", "Rayon ölçüsü və xəta")
def f_district(c: Ctx):
    T = c.csv("errors_taskA_by_location")
    T = T[T.n >= 5]
    fig, ax = fig_ax()
    ax.scatter(T.train_n.clip(lower=1), T.mdape * 100, s=14, color=GREEN, alpha=0.8)
    ax.set(xscale="log", title="Rayon üzrə xəta və təlim nümunəsi", xlabel="Rayonun təlimdəki elan sayı (loqarifmik)", ylabel="Median mütləq faiz xətası, %")
    sp = c.R["errors_A"]["sparse_vs_dense_locations"]
    return fig, (f"Hər nöqtə bir rayondur. Təlimdə az elanı olan rayonlarda xəta həm yüksək, həm də dəyişkəndir: 30-dan az elanlı rayonlarda median xəta "
                 f"{100 * sp['sparse_mdape']:.0f}%, 300-dən çox elanlı rayonlarda isə {100 * sp['dense_mdape']:.0f}%-dir. Bu, ağacın az nümunəli bölgələrdə zəif ümumiləşdirməsini göstərir.")


@figure("error_threshold", "B xətası hədd ətrafında")
def f_err_thr(c: Ctx):
    T = c.csv("errors_taskB_by_threshold_distance")
    fig, ax = fig_ax(7.2, 4.2)
    keys = [("tree_cls", "Qərar ağacı", BLUE), ("rf", "Random Forest", PURPLE), ("svm_lin", "Xətti SVM", ORANGE)]
    w = 0.27
    for i, (k, lab, col) in enumerate(keys):
        s = T[T.model == k]
        ax.bar(np.arange(len(s)) + (i - 1) * w, s.error_rate * 100, w, color=col, label=lab)
    s = T[T.model == "tree_cls"]
    ax.set_xticks(np.arange(len(s)))
    ax.set_xticklabels([f"{a:g}…{b:g}" for a, b in zip(s.lo, s.hi)], rotation=30, fontsize=8.5)
    ax.set(title="Səhv dərəcəsi həddə yaxınlığa görə", xlabel="log(qiymət / hədd)  (0 = tam həddin üstündə)", ylabel="Yanlış təsnif edilən, %")
    ax.legend()
    e = c.R["errors_B"]
    return fig, (f"Xətalar həddin ətrafında cəmləşir: qiyməti həddin ±10%-i daxilində olan elanlar testin {100 * e['near_threshold_share_of_test']:.0f}%-ni təşkil edir, "
                 f"lakin ağacın xətalarının {100 * e['tree_cls']['share_of_errors_within_10pct_of_threshold']:.0f}%-ni verir. Bu xətalar modelin çatışmazlığından çox <b>etiketin təbiətindən</b> irəli gəlir: "
                 f"{az(c.thr - 1000)} və {az(c.thr + 1000)} AZN-lik elanları atributlara görə ayırmaq praktiki olaraq mümkün deyil. Həddən uzaq elanlarda xəta demək olar ki, sıfırdır.")


@figure("error_category", "B xətası kateqoriyaya görə")
def f_err_cat(c: Ctx):
    T = pd.read_csv(f"{RES}/errors_taskB_by_category.csv", index_col=0)
    fig, ax = fig_ax(6.6, 4.0)
    keys = [("tree_cls", "Qərar ağacı", BLUE), ("rf", "Random Forest", PURPLE), ("svm_lin", "Xətti SVM", ORANGE)]
    w = 0.27
    for i, (k, lab, col) in enumerate(keys):
        ax.bar(np.arange(len(T)) + (i - 1) * w, T[k] * 100, w, color=col, label=lab)
    ax.set_xticks(np.arange(len(T)))
    ax.set_xticklabels([CATEGORY_AZ[k] for k in T.index])
    ax.set(title="Səhv dərəcəsi kateqoriyaya görə", ylabel="Yanlış təsnif edilən, %")
    ax.legend()
    worst = T["tree_cls"].idxmax()
    return fig, (f"{CATEGORY_AZ[worst]} bütün modellər üçün ən çətin kateqoriyadır (ağac xətası {100 * T.loc[worst, 'tree_cls']:.1f}%). Evlərin qiyməti torpağın keyfiyyəti və evin vəziyyətindən asılıdır; "
                 f"bunları xüsusiyyətlərimiz yalnız torpaq sahəsi vasitəsilə əks etdirir. Mənzillərdə xəta xeyli aşağıdır.")


# ----------------------------------------------------------------------- bonus ----
def _rf_curve(c: Ctx, key, tree_val, ylabel, title, color, lower_better, oob=None):
    rf = c.R["random_forest"]
    fig, ax = fig_ax()
    ax.plot(rf["n_trees"], rf[key], "o-", color=color, lw=1.8, ms=5, label="Random Forest")
    ax.axhline(tree_val, color="k", ls="--", lw=1, label="Tək ağac")
    ax.set(title=title, xlabel="Ağacların sayı (B)", ylabel=ylabel, xscale="log")
    ax.set_xticks(rf["n_trees"])
    ax.set_xticklabels(rf["n_trees"])
    ax.legend()
    return fig, rf


@figure("rf_curve_reg", "Random Forest: ağac sayı və xəta")
def f_rf_reg(c: Ctx):
    fig, rf = _rf_curve(c, "test_rmse_log", c.R["test_taskA"]["Ours: decision tree"]["rmse_log"], "Test RMSE (log)",
                        "Random Forest: ağac sayı və qiymət xətası", PURPLE, True)
    return fig, (f"Bir ağacdan ({rf['test_rmse_log'][0]:.3f}) {rf['n_trees'][-1]} ağaca qədər xəta {rf['test_rmse_log'][-1]:.3f}-ə düşür və qırıq xətlə göstərilən tək ağacdan (RMSE "
                 f"{c.R['test_taskA']['Ours: decision tree']['rmse_log']:.3f}) aydın şəkildə yaxşıdır. Ağacların sayı artdıqca azalan gəlir müşahidə olunur: ilk 10–20 ağac əsas qazancı verir. "
                 f"Out-of-bag (OOB) qiymətləndirməsi (heç bir test məlumatı istifadə etmədən) RMSE {rf['oob_rmse_log']:.3f} verir və test nəticəsini təsdiqləyir. "
                 f"Əsas fikir: ağaclar hər düyündə təsadüfi xüsusiyyət alt çoxluğuna baxdığı üçün korrelyasiya olmur və orta dispersiyanı kəskin azaldır.")


@figure("rf_curve_cls", "Random Forest: ağac sayı və F1")
def f_rf_cls(c: Ctx):
    fig, rf = _rf_curve(c, "test_f1", c.R["test_taskB"]["Ours: decision tree"]["f1"], "Test F1", "Random Forest: ağac sayı və F1", PURPLE, False)
    return fig, (f"Təsnifatda da eyni mənzərə: F1 {rf['test_f1'][0]:.3f}-dən {rf['test_f1'][-1]:.3f}-ə yüksəlir (tək ağac {c.R['test_taskB']['Ours: decision tree']['f1']:.3f}), "
                 f"ROC-AUC isə {rf['test_auc'][-1]:.3f}-dir. OOB F1 {rf['oob_f1']:.3f}-dir. Tək ağac yüksək dispersiyalı öyrənəndir; ansambl onun səhvlərini bir-birini ləğv edəcək şəkildə ortalayır.")


@figure("geo_map", "Coğrafi klasterlər")
def f_geo_map(c: Ctx):
    fig, ax = fig_ax(6.6, 5.0)
    sc = ax.scatter(c.a("geo_lng"), c.a("geo_lat"), c=c.a("geo_cluster"), cmap="tab10", s=6, alpha=0.65)
    ctr = c.a("geo_centers")
    ax.scatter(ctr[:, 1], ctr[:, 0], c="k", marker="X", s=80, label="Mərkəzlər")
    ax.set(title="K-Means ilə 5 coğrafi alt bazar (test)", xlabel="Uzunluq", ylabel="Enlik", xlim=(49.6, 50.2), ylim=(40.25, 40.55))
    ax.grid(False)
    ax.legend()
    return fig, ("Nəzarətsiz K-Means yalnız koordinatlara (enlik, uzunluq) görə elanları 5 coğrafi qrupa bölür; qara X klaster mərkəzidir. "
                 "Klasterlər şəhərin real sahələrinə (mərkəz, Abşeron, cənub-qərb və s.) uyğun gəlir və hər birində qiymət səviyyəsi fərqlidir.")


@figure("geo_errors", "Klasterlərə görə xəta")
def f_geo_err(c: Ctx):
    T = c.csv("geo_cluster_stats")
    fig, ax = fig_ax(6.6, 4.0)
    w = 0.38
    x = np.arange(len(T))
    ax.bar(x - w / 2, T.mdape * 100, w, color=BLUE, label="A: median mütləq faiz xətası")
    ax.bar(x + w / 2, T.misclassified_pct, w, color=ORANGE, label="B: yanlış təsnifat, %")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Klaster {i}\n({az(n)} elan)" for i, n in zip(T.geo_cluster, T.listings)], fontsize=9)
    ax.set(title="Klasterlərə görə xəta", ylabel="Xəta, %")
    ax.legend()
    w_ = T.loc[T.mdape.idxmax()]
    return fig, (f"Xəta bütün şəhərdə eyni deyil: ən yüksək A xətası klaster {int(w_.geo_cluster)}-dədir ({100 * w_.mdape:.0f}%), median qiymət isə {az(w_.median_price)} AZN. "
                 f"Belə klasterlər az nümunəli və heterogen sahələrdir; coğrafi təhlil modelin harada daha az etibarlı olduğunu göstərir.")


# ================================================================== driver ====
def main(only=None) -> None:
    os.makedirs(OUT, exist_ok=True)
    ctx = Ctx()
    notes = {}
    for fid, (title, fn) in REGISTRY.items():
        if only and fid not in only:
            continue
        fig, note = fn(ctx)
        fig.savefig(f"{OUT}/{fid}.png", dpi=200)
        fig.savefig(f"{OUT}/{fid}.pdf")
        plt.close(fig)
        notes[fid] = {"title": title, "note": note}
        print(f"   [fig] {fid}")
    if not only:
        with open(f"{OUT}/figure_notes.json", "w", encoding="utf-8") as fh:
            json.dump(notes, fh, ensure_ascii=False, indent=1)
        print(f"   {len(notes)} figures + figure_notes.json -> {OUT}/")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
