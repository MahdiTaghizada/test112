# Bakı əmlak qiymətləri: qərar ağacları və tətbiqi

Bina.az satış elanları (57 619 təmizlənmiş elan) üzərində qərar ağaclarının **sıfırdan, yalnız NumPy ilə** yazılmış implementasiyası və tətbiqi:

- **A tapşırığı:** qiymətin proqnozu (reqressiya, `log(qiymət)` üzərində);
- **B tapşırığı:** elanın «premium» (təlim medianından bahalı) olub-olmaması (təsnifat).

Modellər: CART qərar ağacı (Gini / entropiya / MSE), cost-complexity budaması, Random Forest (OOB ilə) və müqayisə üçün Pegasos SVM (xətti və RBF). scikit-learn yalnız baza müqayisəsi və testlər üçündür, öz modellərimizin içində istifadə olunmur.

## Əsas nəticələr (test çoxluğu)

| Model | B: F1 | B: ROC-AUC | A: R² (log) | A: RMSE (AZN) |
|---|---|---|---|---|
| Qərar ağacı | 0.923 | 0.964 | 0.859 | 133,878 |
| Budanmış ağac | 0.926 | 0.961 | 0.851 | 138,665 |
| **Random Forest (50 ağac)** | **0.942** | **0.987** | **0.909** | **119,171** |
| RBF-SVM (RFF) | 0.903 | 0.969 | – | – |
| Xətti SVM (Pegasos) | 0.866 | 0.942 | – | – |
| Ridge reqressiya | – | – | 0.755 | 149,168 |

Bizim ağac scikit-learn ağacı ilə eyni dəqiqliyi verir (F1 0.923 qarşı 0.922). Rəqəmlər `results/results.json`-dan gəlir; `python -m src.run_all` onları yenidən yaradır.

## Sürətli başlanğıc

Python 3.10+ lazımdır.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Məlumat faylını `data/house_sale.csv` yoluna qoyun (təlimat: `data/README.md`). Sonra:

```bash
python -m src.run_all          # bütün rəqəmlər  (~10 dəq, tək nüvədə; --quick: ~4 dəq sınaq)
python -m src.plots            # 39 qrafik + izahlar (modeli yenidən öyrətmədən, ~1 dəq)
python -m src.build_app_model  # tətbiq üçün model faylı (~3 dəq)
streamlit run app.py           # interaktiv tətbiq
python -m tests.run_tests      # testlər
```

Hazır nəticələr (`results/`, `report/figures/`, `models/app_bundle.joblib`) layihə ilə birlikdə gəlir, ona görə tətbiqi və notebook-u məlumat faylı olmadan da açmaq olar (yalnız notebook-un 2-ci və 4-cü hissələrindəki canlı nümunələr məlumat faylı tələb edir).

## Quruluş

```
app.py                     Streamlit tətbiqi (proqnoz, nəticələr, izahlı qrafiklər)
final_project.ipynb        izahlı icmal (kodu src/-dən çağırır, kod təkrarı yoxdur)
src/
  data_prep.py             yükləmə, təmizləmə, xüsusiyyətlər, bölgü, imputasiya
  decision_tree.py         CART: təsnifat/reqressiya, budama (ccp_alpha), max_features
  bonuses.py               Random Forest (OOB), Ridge, K-Means, PCA
  svm.py                   Pegasos SVM (xətti və RFF-RBF)
  evaluate.py              metriklər, ROC, bootstrap EA, çarpaz yoxlama
  run_all.py               bütün təcrübələr -> results/ (mərhələlər, --resume dəstəyi)
  ablation.py              əlavə xüsusiyyətlər təcrübəsi (yalnız validasiya)
  plots.py                 hər qrafik ayrıca + avtomatik izah (Azərbaycanca)
  labels.py                Azərbaycanca adlar
  predict.py               proqnoz modulu (Streamlit-dən asılı deyil)
  build_app_model.py       tətbiq modelləri (hesabatla eyniliyini yoxlayır)
  make_report_tables.py    results -> LaTeX cədvəlləri və makrolar
tests/                     vahid + inteqrasiya testləri (python -m tests.run_tests)
results/                   bütün rəqəmlər (JSON/CSV/NPZ)
report/                    report_az.tex, report_az.pdf, figures/, tables/
docs/                      HESABAT_IZAHI.md (müdafiə üçün), DEYISIKLIKLER.md, contribution_report.md
presentation/              təqdimat
```

Hazır hesabat: `report/report_az.pdf`. Yenidən tərtib etmək üçün (iki dəfə): `cd report && xelatex report_az.tex` (və ya `tectonic report_az.tex`); Liberation Serif şrifti lazımdır.

## Dizayn qərarları

- **Sızma yoxdur:** təkrar elanlar silinir, qiymətdən törəyən sütunlar çıxarılır, median/premium həddi və imputasiya yalnız təlim hissəsindən öyrənilir.
- **Protokol:** təlimdə öyrət, validasiyada seç (ən sadə konfiqurasiya qaydası), testi bir dəfə hesabla. Seed = 42.
- **Düzgünlük yoxlamaları:** ağac, budama və SVM scikit-learn ilə müqayisə edilir; vahid testlər Random Forest-in tək ağacdan yaxşı olmasını və OOB-nin dürüstlüyünü yoxlayır.
- **Mənfi nəticələr də yazılır:** rayon/şəbəkə hədəf kodlaşdırması və nisbət xüsusiyyətləri validasiyada fayda vermədi; budama reqressiyada testdə fayda vermədi.

## Məhdudiyyətlər

Elan qiyməti real satış qiyməti deyil; məlumat əsasən Bakıdandır və vaxt üzrə dəyişikliyi əks etdirmir. Ağac əsaslı modellər təlim diapazonundan kənara çıxa bilmir: ən bahalı elanlar sistematik aşağı qiymətləndirilir. «Premium» həddi medianda olduğu üçün xətaların təxminən yarısı həddə yaxın elanlardadır. Ətraflı: hesabatın VII bölməsi.
