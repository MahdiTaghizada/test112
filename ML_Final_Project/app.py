"""
Bakı əmlak qiymətləri – qərar ağacları (Streamlit tətbiqi).

    streamlit run app.py

Modellər layihənin özünün NumPy implementasiyasıdır (src/decision_tree.py, src/bonuses.py).
Əvvəlcə bir dəfə:  python -m src.run_all  →  python -m src.plots  →  python -m src.build_app_model
Bütün rəqəmlər results/results.json-dan oxunur (tətbiqdə əl ilə yazılmış nəticə yoxdur).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.labels import CATEGORY_AZ, model_az
from src.predict import BUNDLE_PATH, YESNO, Predictor

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "report" / "figures"
RESULTS = ROOT / "results" / "results.json"

FIGURE_GROUPS = {
    "Verilənlər": ["eda_price", "eda_log_price", "eda_area_price", "eda_location", "eda_rooms", "eda_category"],
    "Qərar ağacının öyrədilməsi": ["tree_depth_cls", "tree_depth_reg", "tree_leaf_cls", "tree_leaf_reg", "tree_learning_curve"],
    "Budama": ["tree_pruning_cls", "tree_pruning_reg"],
    "Ağacın quruluşu": ["tree_diagram_cls", "tree_diagram_reg"],
    "Random Forest": ["rf_curve_reg", "rf_curve_cls"],
    "Modellərin müqayisəsi": ["model_cmp_cls", "model_cmp_reg", "roc", "confusion_tree", "confusion_pruned", "confusion_rf",
                              "confusion_svm", "fit_time"],
    "Xüsusiyyət əhəmiyyəti": ["importance_cls", "importance_reg", "importance_svm"],
    "Xəta təhlili": ["pred_vs_actual", "pred_vs_actual_rf", "bias_decile", "error_district", "error_threshold", "error_category"],
    "SVM (müqayisə üçün)": ["svm_objective", "svm_margin", "svm_schedules"],
    "Coğrafi təhlil": ["geo_map", "geo_errors"],
}


# ------------------------------------------------------------------ loading ----
@st.cache_resource(show_spinner="Modellər yüklənir…")
def load_predictor() -> Predictor:
    return Predictor.load(str(ROOT / BUNDLE_PATH))


@st.cache_data
def load_results() -> dict:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


@st.cache_data
def load_notes() -> dict:
    return json.loads((FIG / "figure_notes.json").read_text(encoding="utf-8"))


def md(text: str) -> str:
    """figure notes use <b>…</b>; Streamlit markdown wants **…**."""
    return re.sub(r"</?b>", "**", text)


def show_image(path: Path):
    try:
        st.image(str(path), use_container_width=True)
    except TypeError:                                  # older Streamlit
        st.image(str(path))


def azn(x: float) -> str:
    return f"{x:,.0f} AZN".replace(",", " ")


# --------------------------------------------------------------- tab: predict ----
def tab_predict(P: Predictor, R: dict):
    st.subheader("Qiymət proqnozu")
    st.caption("Elanın xüsusiyyətlərini daxil edin; model həm təxmini qiyməti, həm də elanın «premium» (medianın üstündə) olub-olmadığını proqnozlaşdırır.")
    thr = P.threshold

    left, right = st.columns([3, 2])
    with left:
        c1, c2 = st.columns(2)
        category = c1.selectbox("Əmlak növü", list(CATEGORY_AZ), format_func=lambda k: CATEGORY_AZ[k])
        names = ["— digər / koordinatları özüm yazıram —"] + P.district_names()
        district = c2.selectbox("Ərazi (metro / rayon / qəsəbə)", names)
        auto = P.district_coords(district) if district != names[0] else None
        key = district if auto else "manual"
        c3, c4 = st.columns(2)
        lat = c3.number_input("Enlik", 40.0, 41.0, float(auto[0]) if auto else 40.3953, 0.001, format="%.4f", key=f"lat_{key}")
        lng = c4.number_input("Uzunluq", 49.0, 51.0, float(auto[1]) if auto else 49.8822, 0.001, format="%.4f", key=f"lng_{key}")
        c5, c6, c7 = st.columns(3)
        area = c5.number_input("Sahə (m²)", 10.0, 1500.0, 75.0, 1.0)
        rooms = c6.number_input("Otaq sayı", 1, 10, 3, 1)
        house = category == "house_villa"
        land = c7.number_input("Torpaq sahəsi (sot)", 0.0, 500.0, 4.0 if house else 0.0, 0.5, disabled=not house)
        c8, c9 = st.columns(2)
        floor = c8.number_input("Mərtəbə", 1, 60, 5, 1, disabled=house)
        total = c9.number_input("Binanın mərtəbə sayı", 1, 60, 9, 1, disabled=house)
        c10, c11, c12, c13 = st.columns(4)
        rep = c10.selectbox("Təmirli", list(YESNO), index=0)
        mort = c11.selectbox("İpoteka", list(YESNO), index=1)
        bill = c12.selectbox("Çıxarış", list(YESNO), index=0)
        owner = c13.selectbox("Mülkiyyətçi", list(YESNO), index=1)
    with right:
        model = st.radio("Model", ["forest", "tree"], horizontal=False,
                         format_func=lambda m: "Random Forest (daha dəqiq)" if m == "forest" else "Qərar ağacı (izah olunan)")
        A, B = R["test_taskA"], R["test_taskB"]
        rf_key = [k for k in A if "forest" in k][0]
        if model == "forest":
            st.info(f"Test nəticəsi: R² = {A[rf_key]['r2_log']:.3f}, F1 = {B[rf_key]['f1']:.3f}")
        else:
            st.info(f"Test nəticəsi: R² = {A['Ours: decision tree']['r2_log']:.3f}, F1 = {B['Ours: decision tree']['f1']:.3f}")
        go = st.button("Proqnozlaşdır", type="primary")

    if go:
        frame = P.frame(area_m2=area, rooms=rooms, floor=floor, total_floors=total, land_sot=land, lat=lat, lng=lng,
                        category=category, district="" if district == names[0] else district, repaired=YESNO[rep],
                        has_mortgage=YESNO[mort], has_bill_of_sale=YESNO[bill], is_owner=YESNO[owner])
        show_prediction(P.predict(frame, model), R, thr)

    st.divider()
    st.markdown("#### Real elanla yoxla")
    st.caption("Test hissəsindən (modelin təlimdə görmədiyi) təsadüfi real elan seçilir; modellərin proqnozu real qiymətlə müqayisə olunur.")
    if st.button("Təsadüfi real elan götür"):
        i = int(np.random.default_rng().integers(0, 10_000))
        s = P.sample_listing(i)
        frame = P.frame(area_m2=s["area_m2"], rooms=s["rooms"], floor=s["floor"], total_floors=s["total_floors"],
                        land_sot=s["land_sot"] if s["land_sot"] == s["land_sot"] else 0.0, lat=s["lat"], lng=s["lng"],
                        category=s["category"], district=s["location"], repaired=s["repaired"], has_mortgage=s["has_mortgage"],
                        has_bill_of_sale=s["has_bill_of_sale"], is_owner=s["is_owner"])
        a, b = P.predict(frame, "tree"), P.predict(frame, "forest")
        rooms_txt = "" if s["rooms"] != s["rooms"] else f", {s['rooms']:.0f} otaq"
        st.write(f"**{CATEGORY_AZ[s['category']]}**, {s['location']}, {s['area_m2']:.0f} m²{rooms_txt}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Real qiymət", azn(s["price"]))
        m2.metric("Qərar ağacı", azn(a.price), f"{100 * (a.price - s['price']) / s['price']:+.0f}%")
        m3.metric("Random Forest", azn(b.price), f"{100 * (b.price - s['price']) / s['price']:+.0f}%")
        st.caption(f"Real tier: {'premium' if s['price'] > thr else 'standart'} · ağac: {'premium' if a.tier else 'standart'} · "
                   f"forest: {'premium' if b.tier else 'standart'}")


def show_prediction(pr, R: dict, thr: float):
    for w in pr.warnings:
        st.warning(w)
    m1, m2, m3 = st.columns(3)
    m1.metric("Təxmini qiymət", azn(pr.price))
    if pr.low is not None:
        m1.caption(f"Ağacların 80% aralığı: {azn(pr.low)} – {azn(pr.high)}")
    else:
        m1.caption(f"Tipik xəta ≈ ±{100 * R['errors_A']['median_ape_overall']:.0f}% (test medianı)")
    m2.metric("Premium ehtimalı", f"{100 * pr.p_premium:.0f}%")
    m3.metric("Sinif", "Premium" if pr.tier else "Standart")
    m3.caption(f"Hədd: {azn(thr)} (təlim medianı)")
    st.progress(float(min(max(pr.p_premium, 0.0), 1.0)))
    if pr.steps:
        with st.expander("Ağac bu qərara necə gəldi? (qərar yolu)"):
            st.caption("Təsnifat ağacının kökdən yarpağa verdiyi sualları. Hər sətirdə düyündəki təlim elanlarının sayı göstərilir.")
            st.dataframe(pd.DataFrame(pr.steps).rename(columns={"question": "Sual", "answer": "Cavab", "samples": "Elan sayı"}),
                         hide_index=True)
    st.caption("Proqnoz statistik təxmindir (Bakı elanları, məlum mənbədən), rəsmi qiymətləndirmə deyil.")


# --------------------------------------------------------------- tab: results ----
def tab_results(R: dict):
    st.subheader("Modellərin müqayisəsi (test çoxluğu)")
    d = R["data"]
    st.caption(f"{d['rows']:,} təmizlənmiş elan · təlim / validasiya / test = {d['n_train']:,} / {d['n_val']:,} / {d['n_test']:,} · "
               f"hiperparametrlər yalnız validasiyada seçilib, test bir dəfə hesablanıb.".replace(",", " "))
    B, A = R["test_taskB"], R["test_taskA"]
    keep = lambda k: not k.startswith(("sklearn SGD", "Ours: RFF", "sklearn SVC"))
    tb = pd.DataFrame([{"Model": model_az(k), "F1": v["f1"], "Dəqiqlik": v["accuracy"], "ROC-AUC": v["roc_auc"],
                        "Təlim (san.)": v["fit_s"]} for k, v in B.items() if keep(k)])
    ta = pd.DataFrame([{"Model": model_az(k), "R² (log)": v["r2_log"], "RMSE (log)": v["rmse_log"],
                        "RMSE (AZN)": v["rmse_azn"], "MAE (AZN)": v["mae_azn"]} for k, v in A.items()])
    c1, c2 = st.columns(2)
    c1.markdown("**B: premium / standart**")
    c1.dataframe(tb.round(3), hide_index=True)
    c2.markdown("**A: qiymət proqnozu**")
    c2.dataframe(ta.round(3), hide_index=True)
    notes = load_notes()
    for fid in ("model_cmp_cls", "model_cmp_reg"):
        show_figure(fid, notes)


def show_figure(fid: str, notes: dict):
    p = FIG / f"{fid}.png"
    if not p.exists():
        st.warning(f"{fid}.png tapılmadı – əvvəlcə `python -m src.plots` işlədin.")
        return
    st.markdown(f"**{notes[fid]['title']}**")
    show_image(p)
    st.markdown(md(notes[fid]["note"]))


def tab_figures():
    notes = load_notes()
    group = st.selectbox("Bölmə", list(FIGURE_GROUPS))
    for fid in FIGURE_GROUPS[group]:
        if fid in notes:
            show_figure(fid, notes)
            st.divider()


def tab_about(R: dict):
    cfg, p = R["configs"], R["pruning"]
    st.subheader("Layihə haqqında")
    st.markdown(f"""
**Məqsəd.** Bakı daşınmaz əmlak elanlarında qərar ağaclarının tətbiqi: (A) qiymətin proqnozu (reqressiya, log-qiymət üzərində) və
(B) elanın «premium / standart» olması (təsnifat, hədd = təlim medianı).

**Modellər** (hamısı saf NumPy ilə yazılıb, scikit-learn yalnız müqayisə üçündür):
- **CART qərar ağacı** – təsnifat üçün Gini/entropiya, reqressiya üçün MSE; `max_depth={cfg['tree_cls']['max_depth']}`, validasiyada seçilib.
- **Cost-complexity budama** – tam ağacdan zəif budaqların kəsilməsi ({p['cls_leaves'][0]} → {p['cls_leaves'][1]} yarpaq).
- **Random Forest** – bootstrap + hər düyündə təsadüfi xüsusiyyət alt çoxluğu, {cfg['random_forest']['n_trees']} ağac, OOB qiymətləndirməsi.
- **SVM (Pegasos, RFF-RBF)** – ağacla müqayisə üçün.

**Dürüst məhdudiyyətlər.**
- Elan qiymətidir (təklif), real satış qiyməti deyil; məlumat vaxtla dəyişir.
- Qərar ağacı və Random Forest təlim diapazonundan kənara çıxa bilmir: ən bahalı elanlar sistematik olaraq aşağı qiymətləndirilir.
- «Premium» həddi medianın ətrafında ədalətli ayırd edilə bilməz: xətaların çoxu həddə yaxın elanlardadır.
- Ərazi adı yalnız tipinə görə (metro/rayon/qəsəbə) istifadə olunur; koordinatlar məkanı təmsil edir.
""")


# ------------------------------------------------------------------------ main ----
def main():
    st.set_page_config(page_title="Bakı əmlak – qərar ağacları", page_icon="🌳", layout="wide")
    st.title("🌳 Bakı əmlak qiymətləri: qərar ağacları")
    st.caption("Saf NumPy ilə yazılmış CART ağacı və Random Forest · ML yekun layihəsi")
    if not RESULTS.exists() or not (ROOT / BUNDLE_PATH).exists():
        st.error("Nəticələr və ya model faylı tapılmadı. Əvvəlcə işlədin: "
                 "`python -m src.run_all` → `python -m src.plots` → `python -m src.build_app_model`")
        return
    R, P = load_results(), load_predictor()
    t1, t2, t3, t4 = st.tabs(["Proqnoz", "Nəticələr", "Qrafiklər və izahlar", "Layihə haqqında"])
    with t1:
        tab_predict(P, R)
    with t2:
        tab_results(R)
    with t3:
        tab_figures()
    with t4:
        tab_about(R)


main()
