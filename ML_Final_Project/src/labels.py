"""Azerbaijani display names shared by the figures, the report and the web app."""

FEATURE_AZ = {
    "area_m2": "Sahə (m²)", "rooms": "Otaq sayı", "floor": "Mərtəbə", "total_floors": "Binanın mərtəbə sayı",
    "floor_ratio": "Mərtəbə nisbəti", "is_first_floor": "1-ci mərtəbədir", "is_last_floor": "Son mərtəbədir",
    "land_sot": "Torpaq sahəsi (sot)", "lat": "Enlik", "lng": "Uzunluq", "dist_center_km": "Mərkəzə məsafə (km)",
    "repaired": "Təmirlidir", "has_mortgage": "İpoteka var", "has_bill_of_sale": "Çıxarış var", "is_owner": "Mülkiyyətçidir",
    "cat_new_build": "Yeni tikili", "cat_old_stock": "Köhnə tikili", "cat_house_villa": "Həyət evi / bağ evi",
    "loc_metro": "Metro ərazisi", "loc_district": "Rayon ərazisi", "loc_settlement": "Qəsəbə", "loc_other": "Digər ərazi",
    "rooms_missing": "Otaq sayı yoxdur", "floor_missing": "Mərtəbə yoxdur", "repaired_missing": "Təmir məlumatı yoxdur",
}
CATEGORY_AZ = {"new_build": "Yeni tikili", "old_stock": "Köhnə tikili", "house_villa": "Həyət evi / bağ evi"}
TIER_AZ = {0: "Standart", 1: "Premium"}

# model display names (keys = names used in results.json)
MODEL_AZ = {
    "Ours: decision tree": "Qərar ağacı",
    "Ours: pruned tree (CCP)": "Budanmış ağac",
    "sklearn DecisionTreeClassifier": "sklearn ağacı", "sklearn DecisionTreeRegressor": "sklearn ağacı",
    "Ours: Pegasos linear SVM": "Xətti SVM (Pegasos)",
    "sklearn SGDClassifier (hinge, averaged)": "sklearn SGD (orta.)",
    "sklearn SGDClassifier (hinge, no averaging)": "sklearn SGD (sadə)",
    "Ours: Pegasos + RFF (RBF) SVM": "RBF-SVM (RFF)",
    "Ours: Ridge regression": "Ridge reqressiya",
    "Baseline: always 'standard'": "Baza: həmişə «standart»",
    "Baseline: train-mean log price": "Baza: orta qiymət",
}


def model_az(name: str) -> str:
    if name.startswith("Ours: random forest"):
        return "Random Forest (" + name.split("(")[1].replace(" trees)", " ağac)")
    if name.startswith("Ours: RFF SVM"):
        return "RBF-SVM (alt nümunə)"
    if name.startswith("sklearn SVC"):
        return "sklearn SVC-RBF (alt nümunə)"
    return MODEL_AZ.get(name, name)
