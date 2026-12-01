# Bu təkmilləşdirmə zamanı nələr dəyişdi

## 1. Tapılan və düzəldilən problemlər

| Problem | Nə idi | Necə düzəldildi |
|---|---|---|
| **Random Forest səhv idi** | Xüsusiyyət alt çoxluğu hər *ağac* üçün bir dəfə seçilirdi («random subspace»). Nəticədə 20 ağaclı forest (F1 0.860) tək ağacdan (0.923) pis idi və ağac sayı artdıqca pisləşirdi. Hesabatdakı «Random Forest daha güclü ansambl nəticəsi verir» iddiası öz nəticələri ilə təsdiqlənmirdi. | Alt çoxluq hər *düyündə* seçilir; bootstrap + OOB + yumşaq səsvermə. İndi forest tək ağacı aydın üstələyir (F1 0.942, R² 0.909). |
| `app.py` işləmirdi | Canlı proqnoz modelin gözlədiyi 25 xüsusiyyəti vermirdi (mətn dəyərləri, yanlış log-transform), log-qiyməti AZN kimi göstərirdi, mövcud olmayan açarlara (`classification_errors`) və `images/` qovluğuna müraciət edirdi, 877 yarpaqlı ağacı `plot_tree` ilə çəkirdi (oxunmaz və çox yavaş), metrikləri əl ilə yazırdı (92.20% və README-də 92.29%). Sənədlər (QURULMA) mövcud olmayan funksiyaları təsvir edirdi. | Tətbiq yenidən yazıldı: məntiq `src/predict.py`-dadır (test olunur), eyni xüsusiyyət yolundan (`data_prep.make_features`) istifadə edir, qərar yolunu göstərir, bütün rəqəmlər `results.json`-dan oxunur, model hesabatla eyni olduğunu yoxlayan skriptlə qurulur. |
| UI modelləri layihənin modelləri deyildi | `train_ui_models.py` scikit-learn modellərini öyrədirdi, hesabat isə NumPy modellərindən danışırdı. | `build_app_model.py` layihənin öz ağac və forest-lərini öyrədir və test metriklərinin `results.json` ilə eyni olduğunu `assert` ilə yoxlayır. |
| Notebook kod təkrarı idi | `final_project.ipynb` `src/`-in surətini saxlayırdı və ondan fərqlənirdi (məs. epox sayı 300 və 3000). | Nazik, izahlı notebook: `src/`-dən çağırır, nəticə və qrafikləri göstərir. |
| Qrafiklər | Çoxpanelli, kiçik şriftli, ingilis dilli şəkillər; bəziləri kəsilmiş oxlarla. | Hər qrafik ayrıca, Azərbaycanca, avtomatik yaradılan izahla (39 qrafik). Hesabatda alt-şəkillər (a)(b)(c) ilə düzülüb. |
| Köhnəlmiş sənədlər | README, QURULMA, hesabat izahı bir-birinə zidd idi, `/home/mehti/...` yolu və köhnə rəqəmlər var idi. | Tək README; `docs/HESABAT_IZAHI.md` yeni nəticələrlə yeniləndi. |
| `requirements.txt` | Python 3.12 üçün dəqiq versiyalar, `.venv` isə 3.11 idi; `app.py`-da Python 3.12-yə xas f-string. | Minimum versiyalar; kod Python 3.10+ ilə uyğundur. |

## 2. Yeni

- **Cost-complexity budaması** (`DecisionTree(ccp_alpha=...)`, `.pruned(alpha)`): scikit-learn ilə yarpaq sayı üzrə yoxlanılıb.
- `max_features` (hər düyündə təsadüfi alt çoxluq), `decision_path`, `compact()` (modelin yüngül saxlanması).
- `src/plots.py`: qrafiklər nəticələrdən ayrıca çəkilir; izah mətnləri rəqəmlərlə birlikdə koddan yaranır.
- `src/ablation.py`: əlavə xüsusiyyətlərin təcrübəsi (fayda vermədi, hesabata mənfi nəticə kimi yazılıb).
- `run_all.py` mərhələlərə bölünüb, `--resume` ilə yarımçıq qalan icranı davam etdirir.
- Hesabat: budama, Random Forest, ablation bölmələri; cədvəllər Azərbaycancadır; vaxt rəqəmləri makrodur (`tables/numbers.tex`), yəni yenidən icradan sonra mətn əl ilə düzəldilmir.
- Testlər: 17-dən 34-ə (budama, forest keyfiyyəti, OOB, predict, tətbiqin smoke testi, nəticələrin uyğunluğu).

## 3. Nəticələr (test)

| | Əvvəl | İndi |
|---|---|---|
| Qərar ağacı F1 / R² | 0.923 / 0.859 | dəyişməyib (bit-bit təkrarlandı) |
| Random Forest F1 / R² | 0.860 / yoxdur (RMSE_log 0.282) | **0.942 / 0.909** |
| Budanmış ağac | yox | F1 0.926 (706 yarpaq); reqressiyada fayda yoxdur |

Əvvəlki bütün modellərin metrikləri yeni mühitdə (başqa maşın, yeni kitabxanalar) eyni dəqiqliklə təkrarlandı.

## 4. Silinənlər

`.venv/` (37 mindən çox fayl, Windows-a xas), `bin/tectonic.exe` (50 MB Windows icraçısı; sizdə var), `__pycache__`, LaTeX aralıq faylları (`.aux`, `.log`, `.out`, `.synctex.gz`, `.fdb_latexmk`, `.fls`), `.~lock` faylı, köhnə `binaaz_models.joblib` (15 MB) və `ui_metrics.json`, `train_ui_models.py`, `QURULMA_VE_ISTIFADE.md`, `report_explanation_az.md` (→ `docs/HESABAT_IZAHI.md`), köhnə şəkil dublikatları (`fig_*` və `eda_*`/`roc_curve` kimi ikinci dəst).

## 5. Dürüst qeydlər

- **Streamlit-i canlı işlədə bilmədim** (mühitdə internet yox idi). Tətbiqin məntiqi `predict.py` testləri və Streamlit-i əvəz edən saxta modulla bütün tab/budaqların icrası ilə yoxlanıldı; yəni kodun xətasız işlədiyi təsdiqlənib, lakin səhifənin *vizual görünüşünü* öz maşınınızda yoxlayın (`streamlit run app.py`).
- Vaxt ölçmələri mənim maşınımdandır (tək nüvə). Sizin maşında `python -m src.run_all` və `python -m src.make_report_tables` ilə yenilənir.
- `presentation/*.pptx` toxunulmayıb: slaydlar şəkil formatındadır, köhnə nəticələri göstərir (Random Forest və budama yoxdur).
- `docs/contribution_report.md` və hesabatın «Alətlər və Təşəkkürlər» bölməsindəki müəllif və süni intellekt istifadəsi qeydləri sizin sözlərinizdir; bu təkmilləşdirmədən sonra kurs tələblərinə uyğun yeniləyin.
