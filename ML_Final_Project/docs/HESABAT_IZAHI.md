# Hesabatın izahı: Introduction, Background, Results, Limitations və Conclusion

## 1. Introduction və Background

### Layihənin əsas problemi

Bu layihədə Bakıdakı `bina.az` satış elanlarından istifadə edərək iki məsələ həll olunur:

1. Evin qiymətini proqnozlaşdırmaq.
2. Elanın premium, yoxsa standart olduğunu müəyyənləşdirmək.

Modelə aşağıdakı məlumatlar verilir:

- evin sahəsi;
- otaqların sayı;
- mərtəbə və binanın mərtəbə sayı;
- təmir vəziyyəti;
- koordinatlar və rayon;
- bina tipi;
- torpaq sahəsi;
- ipoteka və kupça məlumatları.

### Niyə bu problem çətindir?

Ev qiyməti yalnız sahədən asılı deyil. Eyni sahədə olan iki evin qiyməti çox fərqli ola bilər. Səbəblər:

- biri şəhərin mərkəzində, digəri kənarda ola bilər;
- biri yeni tikilidə, digəri köhnə tikilidə ola bilər;
- biri təmirli, digəri təmirsiz ola bilər;
- biri metroya və ya dənizə yaxın ola bilər;
- ev və mənzil eyni qiymət məntiqinə malik deyil;
- datasetdə təkrar elanlar, səhvlər və çatışmayan dəyərlər ola bilər.

### Dataset

Başlanğıcda məlumatda 100 775 satış elanı olub. Təmizləmədən sonra 57 619 yaşayış elanı qalıb.

Təmizləmə zamanı:

- eyni URL-yə aid təkrar elanlar silinib;
- fərqli URL ilə yenidən yerləşdirilmiş oxşar elanlar çıxarılıb;
- kommersiya obyektləri, qarajlar və uyğun olmayan kateqoriyalar çıxarılıb;
- səhv və qeyri-real dəyərlər nəzərdən keçirilib;
- qiyməti birbaşa göstərən sütunlar modellərdən çıxarılıb.

Məqsəd odur ki, model qiyməti əzbərləməsin, evin xüsusiyyətlərindən öyrənsin.

### Data leakage nədir?

Data leakage, yəni məlumat sızması, modelə cavabı əvvəlcədən göstərən məlumatın verilməsidir.

Məsələn, `total_price` sütunu onsuz da elan qiymətini təkrar edir. Bu sütun modelə verilsəydi, model qiyməti öyrənməzdi, cavabı birbaşa oxuyardı.

Buna görə aşağıdakı sütunlar çıxarılıb:

- `unit_price`;
- `total_price`;
- elan baxışları;
- `vip` və `featured` məlumatları;
- identifikatorlar;
- satıcı məlumatları.

### Niyə `log(price)` istifadə olunub?

Ev qiymətləri normal paylanmır. Çox ucuz elanlar çoxdur, lakin bir neçə çox bahalı elan bütün hesablamalara güclü təsir göstərə bilər.

Məsələn, 80 000, 120 000, 200 000 və 1 500 000 AZN-lik elanlar eyni paylanmada olduqda sonuncu qiymət çox böyük kənar dəyərdir.

Ona görə model birbaşa qiyməti yox, aşağıdakı ifadəni öyrənir:

$$
\log(\text{price})
$$

Bu transformasiya qiymətlərin paylanmasını daha balanslı edir və modeli daha stabil saxlayır.

### Premium və standart nədir?

Təlim məlumatındakı median qiymət 208 000 AZN olub.

- Qiymət 208 000 AZN-dən yuxarıdırsa: **premium**.
- Qiymət 208 000 AZN-dən aşağıdırsa: **standart**.

Bu hədd yalnız training data-dan götürülüb və validation/test üçün dəyişdirilmədən istifadə olunub. Bu, test məlumatına əsasən qaydanı dəyişməyin qarşısını alır.

## 2. İstifadə olunan modellər

### Decision Tree necə işləyir?

Qərar ağacı məlumatı ardıcıl suallarla kiçik qruplara bölür. Məsələn:

```text
Sahə 120 kvadratmetrdən böyükdür?
    Bəli -> Mərkəzə məsafə 5 km-dən azdır?
        Bəli -> Qiymət yüksəkdir
        Xeyr -> Qiymət orta səviyyədədir
    Xeyr -> Qiymət aşağıdır
```

Təsnifat üçün ağac elanları premium və standart qruplarına ayırır. Reqressiya üçün isə eyni yarpaqdakı evlərin orta qiymətini proqnoz kimi qaytarır.

### SVM nə edir?

SVM premium və standart elanları iki qrupa ayıran sərhəd qurmağa çalışır. Sərhədə ən yaxın müşahidələrə **support vectors** deyilir. Bu nümunələr sərhədin yerinə ən çox təsir edən nümunələrdir.

### Linear SVM və RBF SVM fərqi

Linear SVM məlumatı düz xətt və ya düz müstəvi ilə ayırır. Ev qiymətlərində isə əlaqələr çox vaxt qeyri-xəttidir:

- böyük sahə və mərkəzə yaxınlıq birlikdə qiymətə təsir edir;
- ev tipi və torpaq sahəsi birlikdə vacibdir;
- rayon və təmir vəziyyəti birlikdə fərqli nəticə verir.

RBF SVM bu cür qeyri-xətti əlaqələri öyrənə bilir. Layihədə bunun üçün **Random Fourier Features** istifadə olunub. Bu üsul RBF nüvəsini daha az hesablama ilə yaxınlaşdırır.

## 3. Results: nəticələr

### Əsas nəticələr

Tək modellər arasında **qərar ağacı** SVM-dən yaxşıdır; ən yaxşı ümumi nəticəni isə **Random Forest** (qərar ağaclarından ibarət ansambl) verir.

Qiymət reqressiyası üçün:

| Model | $R^2_{log}$ | RMSE (AZN) | MAE (AZN) |
|---|---|---|---|
| Qərar ağacı | 0.859 | ≈ 133 878 | ≈ 48 227 |
| Budanmış ağac | 0.851 | ≈ 138 665 | ≈ 48 109 |
| **Random Forest (50 ağac)** | **0.909** | **≈ 119 171** | **≈ 36 461** |
| Ridge (xətti) | 0.755 | ≈ 149 168 | ≈ 64 788 |

Premium/standart təsnifatı üçün:

- Random Forest F1 = 0.942 (ROC-AUC 0.987);
- Budanmış ağac F1 = 0.926;
- Decision Tree F1 = 0.923;
- RBF SVM F1 = 0.903;
- Linear Pegasos SVM F1 = 0.866.

### $R^2$ nədir?

$R^2$ modelin hədəf dəyişənindəki dəyişkənliyi nə qədər izah etdiyini göstərir.

- $R^2=1$: ideal nəticə;
- $R^2=0$: model ortalama qiymətdən yaxşı deyil;
- $R^2=0.859$: model log qiymət dəyişkənliyinin təxminən 85.9%-ni izah edir.

Bu, hər evin 85.9% dəqiqliklə proqnozlaşdırılması demək deyil.

### RMSE nədir?

RMSE səhvləri kvadratlaşdıraraq hesablayır. Böyük səhvləri daha ciddi cəzalandırır. RMSE-nin 134 000 AZN olması xüsusilə bahalı elanlarda bəzi böyük səhvlərin olduğunu göstərir.

### MAE nədir?

MAE orta mütləq səhvdir. MAE-nin 48 200 AZN olması model proqnozlarının həqiqi qiymətdən orta hesabla təxminən 48 200 AZN fərqləndiyini göstərir.

### F1 nədir?

F1 iki göstəricini birlikdə nəzərə alır:

- **Precision:** modelin premium dediklərinin neçəsi həqiqətən premiumdur?
- **Recall:** həqiqi premium elanların neçəsi tapılıb?

F1 bu iki göstəricinin balansıdır. 0.923 yüksək nəticədir.

### Niyə qərar ağacı SVM-dən yaxşı olub?

Ev qiymətlərində sərt sərhədlər və qarşılıqlı təsirlər var. Qərar ağacı bu əlaqələri `əgər-belədirsə` qaydaları ilə yaxşı tutur.

Linear SVM əsasən düz xətti əlaqələr tapır. RBF SVM daha mürəkkəb əlaqələri öyrənir, lakin bu datasetdə qərar ağacı qədər yaxşı nəticə verməyib.

### Budama nə verdi, Random Forest nə verdi?

- **Budama** (cost-complexity) tam böyüdülmüş ağacın zəif budaqlarını kəsir: təsnifat ağacı 2 656 yarpaqdan 706 yarpağa enir və dəqiqlik eyni qalır (F1 0.926 qarşı 0.923). Reqressiyada isə testdə fayda vermədi (0.243 qarşı 0.236); validasiyadakı kiçik üstünlük təsadüf idi. Yəni budama ağacı **sadələşdirir**, amma ona **dəqiqlik qazandırmır**.
- **Random Forest** isə tək ağacın əsas problemini, yəni yüksək dispersiyanı həll edir: 50 müxtəlif ağacın orta proqnozu RMSE-ni 11% azaldır. Ağaclar bir-birindən onunla fərqlənir ki, hər düyündə yalnız təsadüfi xüsusiyyət alt çoxluğuna baxırlar.
- **Nəyi itiririk?** Forest-in izah olunabilirliyi tək ağacdan zəifdir: «qərar yolu» yalnız tək ağac üçün göstərilə bilir.
- **Sınanıb, qəbul edilməyib:** rayon və şəbəkə üzrə orta qiymət (hədəf kodlaşdırması), sahə/otaq nisbəti. Heç biri validasiyada F1-i yaxşılaşdırmadı (`results/feature_ablation.csv`).

### scikit-learn ilə müqayisə

Sıfırdan yazılmış modellər scikit-learn modelləri ilə müqayisə edilib:

- bizim qərar ağacının F1-i: 0.923;
- scikit-learn ağacının F1-i: təxminən 0.922;
- Linear Pegasos SVM-in proqnozlarının 99.9%-i `SGDClassifier` ilə eyni olub.

Bu nəticələr özümüz yazdığımız NumPy modellərinin düzgün işlədiyini göstərir.

## 4. Results üçün hazır danışıq mətni

> Nəticələr göstərir ki, tək modellər arasında qərar ağacı SVM-dən yaxşıdır, ən yaxşı nəticəni isə qərar ağaclarından qurulmuş Random Forest verir. Qiymət reqressiyasında tək ağacın loqarifmik miqyasda $R^2$ göstəricisi 0.859, Random Forest-in isə 0.909 olub; orta mütləq səhv təxminən 48 227 AZN-dən 36 461 AZN-ə düşüb.
>
> Premium və standart elanların təsnifatında tək ağac F1=0.923, Random Forest F1=0.942 göstərib; Linear Pegasos SVM-in nəticəsi 0.866, RBF genişləndirməsinin nəticəsi isə 0.903 olub. Ağacın SVM-dən üstün olmasının əsas səbəbi sahə, məkan, bina tipi və torpaq sahəsi arasında qeyri-xətti qarşılıqlı təsirlərin olmasıdır; Random Forest isə tək ağacın dispersiyasını azaldır.
>
> Sıfırdan yazdığımız modelləri scikit-learn modelləri ilə müqayisə etdik. Nəticələr çox yaxın oldu. Bu, NumPy ilə yazılmış modellərin düzgün implementasiya olunduğunu göstərir.

## 5. Limitations: məhdudiyyətlər

### 1. Məlumat elan qiymətləridir

Dataset real satış qiymətlərindən yox, bina.az elanlarından ibarətdir. Elan sahibi 300 000 AZN yaza bilər, amma ev realda 270 000 AZN-ə satıla bilər. Model real əməliyyat qiymətini deyil, elan qiymətini öyrənir.

### 2. Məlumat əsasən Bakıdandır

Datasetin böyük hissəsi Bakıdandır. Buna görə model Gəncə, Sumqayıt və digər şəhərlərdə eyni dəqiqliklə işləməyə bilər.

### 3. Zaman dəyişiklikləri tam nəzərə alınmayıb

Məlumat qısa zaman intervalında toplanıb. İnflyasiya, iqtisadi dəyişikliklər, yeni yollar, metro stansiyaları və tikinti layihələri qiymətlərə təsir edə bilər. Model bu dəyişiklikləri tam öyrənə bilmir.

### 4. Təmizləmə hədləri müəllif seçimidir

Hansı qiymətin və sahənin qeyri-real sayılması əvvəlcədən seçilmiş qaydalara əsaslanır. Başqa hədlər istifadə olunsaydı, nəticələr dəyişə bilərdi.

### 5. Mətn və şəkillər istifadə olunmayıb

Elan mətnində “dənizə mənzərə”, “metroya 5 dəqiqə”, “lüks təmir” kimi vacib məlumatlar ola bilər. Şəkillər də evin vəziyyətini göstərə bilər. Layihədə bu məlumatlar istifadə edilməyib.

### 6. Ev kateqoriyası daha çətindir

Evlərdə torpağın keyfiyyəti, həyət, əlavə tikililər, mənzərə və sənədlər vacibdir. Bu məlumatların çoxu olmadığından evlərdə proqnoz səhvi daha böyükdür.

### 7. Tək əsas bölgü

Əsas nəticələr 70/15/15 train/validation/test bölgüsünə əsaslanır. Daha çox təkrar bölgü və fərqli random seed-lər nəticələrin sabitliyini daha yaxşı yoxlaya bilərdi.

### 8. RBF parametrləri tam optimallaşdırılmayıb

RBF modelində `D=500` seçilib, lakin bu parametr geniş şəkildə yoxlanmayıb. Daha çox feature nəticəni yaxşılaşdıra bilər, amma hesablama vaxtını da artıra bilər.

## 6. Limitations üçün hazır danışıq mətni

> Layihənin bir neçə məhdudiyyəti var. Birincisi, məlumatlar real satış qiymətlərini deyil, elan qiymətlərini göstərir. İkincisi, dataset əsasən Bakıdan ibarətdir və buna görə nəticələri digər şəhərlərə birbaşa tətbiq etmək olmaz. Üçüncüsü, məlumatlar qısa zaman intervalından götürülüb və zaman üzrə qiymət dəyişikliklərini tam ölçə bilmirik.
>
> Bundan əlavə, model elan mətnlərini, şəkilləri, bina yaşını və bəzi keyfiyyət xüsusiyyətlərini istifadə etmir. Buna görə xüsusilə ev kateqoriyasında səhvlər daha böyükdür. Təmizləmə hədləri də müəllif seçimlərinə əsaslanır və başqa hədlər başqa nəticələr verə bilər.
>
> Gələcəkdə daha çox şəhər məlumatı, real satış qiymətləri, elan şəkilləri, mətn təsvirləri və zaman xüsusiyyətləri əlavə edilə bilər.

## 7. Conclusion: nəticə

Layihənin əsas mesajları bunlardır:

1. Sıfırdan yazılmış qərar ağacı və Pegasos SVM işləkdir.
2. Tək modellər arasında qərar ağacı SVM-dən yaxşıdır; ən yaxşı nəticəni qərar ağaclarının ansamblı (Random Forest) verir.
3. Data cleaning model seçimi qədər vacibdir.
4. Data leakage qarşısı alınanda nəticələr daha etibarlı olur.
5. Qərar ağacı qeyri-xətti əlaqələri SVM-dən daha yaxşı tutub; budama ağacı kiçildir, ansambl isə dəqiqliyi artırır.
6. Gələcəkdə mətn, şəkil, zaman və real satış məlumatları əlavə edilə bilər.

Təkrar elanlar saxlanılsaydı, eyni ev həm training, həm də test datasında ola bilərdi. Model həmin evi artıq gördüyü üçün test nəticəsi süni şəkildə yüksək çıxardı. Buna görə layihənin vacib nəticələrindən biri budur:

> Yaxşı model qurmazdan əvvəl məlumatı düzgün təmizləmək lazımdır.

## VIII. Bonus Tədqiqatlar: Tapşırıqlar 8, 9 və 10

Bu bölmədə əsas modellərə əlavə olaraq üç fərqli yanaşma yoxlanılıb. Bunlar əsas nəticəni dəyişmək üçün yox, layihənin daha geniş və modul olduğunu göstərmək üçün həyata keçirilib.

### Tapşırıq 8: Sıfırdan Ridge reqressiyası

Ridge reqressiyası xətti modeldir. Yəni qiyməti xüsusiyyətlərin çəkili cəmi kimi izah etməyə çalışır. Adi xətti model çox böyük əmsallar seçə bilər. Ridge buna görə böyük əmsallara cəza əlavə edir və modeli daha stabil edir.

İstifadə olunan həll:

$$
\hat{\mathbf{w}} = (\mathbf{X}_c^\top \mathbf{X}_c + \lambda\mathbf{I})^{-1}\mathbf{X}_c^\top\mathbf{y}_c
$$

Burada:

- $\mathbf{X}_c$ mərkəzləşdirilmiş xüsusiyyətlər matrisidir;
- $\mathbf{y}_c$ mərkəzləşdirilmiş hədəfdir;
- $\lambda$ regularizasiya gücüdür;
- $\mathbf{w}$ modelin öyrəndiyi əmsallardır.

Validation nəticələrinə əsasən $\lambda^*=0.01$ seçilib. Nəticələr:

- $R^2_{log}=0.755$;
- $RMSE_{log}=0.312$;
- RMSE təxminən 149 000 AZN;
- MAE təxminən 64 800 AZN.

Ridge təlim ortalamasını istifadə edən baza modelindən daha yaxşıdır. Lakin qərar ağacından zəifdir: ağacın $R^2_{log}$ göstəricisi 0.859, MAE-si isə 48 200 AZN-dir.

Səbəb budur ki, Ridge bir xətti sərhəd qurur. Daşınmaz əmlak qiymətlərində isə “mərkəzdədirsə və sahəsi böyükdürsə” kimi birgə, kəskin və qeyri-xətti qaydalar var. Qərar ağacı belə qaydaları daha yaxşı tutur.

### Tapşırıq 9: Sıfırdan Random Forest

Random Forest çoxlu qərar ağacının birlikdə işləməsidir. Bir ağacın səhvi və yüksək dispersiyası ola bilər. Çoxlu müxtəlif ağacı birləşdirmək ümumi nəticəni sabitləşdirir.

İki əsas fikir istifadə olunub:

1. **Bootstrap bagging:** hər ağac təlim məlumatından təkrar seçmə ilə yaradılmış fərqli nümunədə öyrənir.
2. **Hər düyündə təsadüfi xüsusiyyət seçimi:** hər bölünmədə bütün xüsusiyyətlər yox, təsadüfi alt çoxluq ($m=\sqrt{d}$ təsnifat, $m=d/3$ reqressiya) nəzərdən keçirilir. Məhz bu, ağacları bir-birindən fərqləndirir.

Əlavə olaraq **OOB (out-of-bag)** qiymətləndirmə var: hər sətir yalnız onu görməyən ağaclarla proqnozlaşdırılır. Bu, test məlumatına toxunmadan dürüst xəta təxmini verir (OOB RMSE 0.191, test RMSE 0.190).

Ağacların sayı artdıqca:

- log qiymət üzrə test RMSE 0.266-dən (1 ağac) 0.190-ə (50 ağac) düşüb (tək ağac: 0.236);
- təsnifat F1 göstəricisi 0.902-dən 0.942-ə yüksəlib (tək ağac: 0.923).

Bu, **variance reduction**, yəni dispersiyanın azalması deməkdir. Nəticələrdə azalan gəlir var: ilk 10-20 ağac əsas faydanı verir.

**Metodoloji qeyd (səhvin düzəlişi).** Layihənin ilk versiyasında xüsusiyyət alt çoxluğu hər *ağac* üçün bir dəfə seçilirdi (bu, «random subspace» üsuludur). Belə forest tək ağacdan pis idi (10 ağacda RMSE 0.282, tək ağacda 0.236) və ağac sayı artdıqca daha da pisləşirdi. Hər *düyündə* seçimə keçdikdən sonra forest tək ağacı aydın şəkildə üstələyir. Vahid test (`tests/test_trees_extra.py`) indi forest-in tək ağacdan yaxşı olmasını yoxlayır.

### Tapşırıq 10: Coğrafi K-Means və PCA

K-Means nəzarətsiz öyrənmə metodudur. Modelə premium və ya standart kimi hədəf verilmədən, elanları koordinatlarına görə qruplaşdırır.

Yalnız $(lat,lng)$ koordinatları istifadə olunub və $k=5$ seçilib. Nəticədə beş coğrafi qrup yaranıb. Qrupların test median qiymətləri:

- 157 000 AZN;
- 260 000 AZN;
- 158 000 AZN;
- 90 000 AZN;
- 240 000 AZN.

Qruplar səhv səviyyəsinə görə də fərqlənib. MdAPE, yəni median mütləq faiz xətası, müvafiq olaraq 23.0%, 16.3%, 9.6%, 12.7% və 10.5% olub.

Bu nəticə göstərir ki, coğrafi mövqe yalnız qiymətə yox, modelin səhvinə də təsir edir. Bəzi rayonlarda qiymətlər daha sabit və proqnozlaşdırıla biləndir, bəzilərində isə evlərin xüsusiyyətləri daha müxtəlifdir.

PCA, yəni Principal Component Analysis, çoxsaylı ədədi xüsusiyyətləri daha az sayda əsas istiqamətlə izah edir. Burada ilk iki əsas komponent ümumi ədədi xüsusiyyət dispersiyasının 34.8%-ni izah edib. Bu, bütün məlumatın 34.8%-nin iki komponentdə tam saxlanması deyil; sadəcə ən çox variasiyanı izah edən iki istiqamətin payıdır.

### VIII üçün hazır danışıq mətni

> Bonus tədqiqatlarda üç əlavə metod yoxlanıldı. Birinci olaraq Ridge reqressiyası tətbiq edildi. Bu, böyük əmsallara cəza verən xətti modeldir. Ridge modelinin log miqyasda $R^2$ göstəricisi 0.755 oldu. Bu nəticə baza modelindən yaxşıdır, lakin qərar ağacının 0.859 nəticəsindən zəifdir. Səbəb odur ki, Ridge yalnız xətti əlaqələri modelləşdirir, daşınmaz əmlak qiymətlərində isə coğrafi və memarlıq xüsusiyyətləri arasında qeyri-xətti qarşılıqlı təsirlər var.
>
> İkinci olaraq, öz NumPy qərar ağaclarımız əsasında Random Forest quruldu: bootstrap bagging və hər düyündə təsadüfi xüsusiyyət seçimi ilə 50 ağac birləşdirildi. Ağacların sayı artdıqca log qiymətin RMSE-si 0.266-dən 0.190-ə, təsnifat F1-i isə 0.902-dən 0.942-ə yaxşılaşdı və tək ağacı üstələdi. Bu, ansamblda dispersiyanın azaldığını, lakin müəyyən nöqtədən sonra yaxşılaşmanın zəiflədiyini göstərir.
>
> Üçüncü olaraq, koordinatlar üzərində nəzarətsiz K-Means tətbiq edildi. Beş coğrafi qrup fərqli qiymət və xəta profilləri göstərdi. PCA isə iki əsas komponentin ədədi xüsusiyyət variasiyasının 34.8%-ni izah etdiyini göstərdi. Beləliklə, bonuslar əsas kod bazasının yeni metodlarla genişləndirilə bildiyini nümayiş etdirir.

## IX. Nəticə

> Nəticə olaraq, bu layihədə bina.az elanlarından istifadə etməklə ev qiymətlərinin reqressiyası və premium-standart təsnifatı həyata keçirildi. Qərar ağacı və Pegasos SVM modelləri sıfırdan NumPy ilə yazıldı və scikit-learn nəticələri ilə müqayisə edildi.
>
> Tək modellər arasında qərar ağacı üstün oldu (F1=0.923, $R^2_{\log}=0.859$), ən yaxşı nəticəni isə Random Forest verdi (F1=0.942, $R^2_{\log}=0.909$). Bunun əsas səbəbi ev qiymətlərində sahə, məkan, bina tipi və digər xüsusiyyətlər arasında qeyri-xətti əlaqələrin olmasıdır; ansambl isə tək ağacın dispersiyasını azaldır.
>
> Tədqiqat göstərdi ki, təkrarların silinməsi, qiyməti birbaşa göstərən sütunların çıxarılması və training məlumatından düzgün statistika götürülməsi çox vacibdir. Əks halda modelin nəticələri yüksək görünsə də, realda etibarlı olmazdı.
>
> Əsas məhdudiyyətlər datasetin əsasən Bakı elanlarından ibarət olması, real satış qiymətlərinin olmaması və mətn ilə şəkil məlumatlarının istifadə edilməməsidir. Gələcəkdə daha geniş şəhər məlumatları, real satış qiymətləri, elan şəkilləri və mətn təsvirləri əlavə edilə bilər.

## X. Müdafiə üçün mümkün suallar

**Niyə Random Forest tək ağacdan yaxşıdır?** Tək dərin ağac təlim məlumatına həssasdır (yüksək dispersiya). Bootstrap və təsadüfi xüsusiyyət alt çoxluğu ilə qurulmuş çox ağacın orta proqnozu bu dispersiyanı azaldır, meyli (bias) isə demək olar ki, dəyişmir.

**Budama niyə reqressiyada kömək etmədi?** Validasiyada seçilən α-nın üstünlüyü kiçik idi (0.2333 qarşı 0.2340) və validasiya bölgüsünün səs-küyü daxilində qalırdı; testdə təsdiqlənmədi. Bu, sınaq nəticəsini dürüst yazmağın nümunəsidir.

**Ağac niyə ən bahalı elanları aşağı qiymətləndirir?** Ağac yarpaqdakı təlim qiymətlərinin ortasını verir və təlimdə görmədiyi səviyyəyə çıxa bilmir. Random Forest də eyni məhdudiyyətə malikdir (ən bahalı 1% üçün təxminən −34% xəta).

**Təsnifatda niyə 100% dəqiqlik yoxdur?** Etiket median həddi ilə qurulub; həddin ±10%-i daxilindəki elanlar (testin təxminən 12%-i) ağac xətalarının təxminən yarısını verir. Qiyməti 207 000 və 209 000 AZN olan iki elanı atributlara görə ayırmaq praktiki olaraq mümkün deyil.

**Nəticələrin sızması (leakage) necə önlənib?** Təkrar elanlar silinib, qiymətdən törəyən sütunlar çıxarılıb, median/premium həddi yalnız təlim hissəsindən hesablanıb, hiperparametrlər yalnız validasiyada seçilib, test bir dəfə istifadə olunub.

**Nəticələr təkrarlana bilirmi?** Bəli: `python -m src.run_all` bütün rəqəmləri yaradır (seed=42); layihənin ilkin modellərinin nəticələri başqa maşında və yenilənmiş kitabxanalarla eyni dəqiqliklə təkrarlandı.

## Alətlər və Təşəkkürlər

### Süni intellekt köməkçisindən istifadə

İngilis hesabatında qeyd olunur ki, Claude və ChatGPT inkişaf prosesində dəstəkləyici alət kimi istifadə edilib. Onların rolu əsasən kodlaşdırma, test, debugging və kodun təkmilləşdirilməsi olub.

Vacib məqam: hesabatdakı rəqəmlər əl ilə yazılmayıb. Nəticələr `src/run_all.py` tərəfindən yaradılıb. Bu, eksperimentlərin təkrar edilə bildiyini və rəqəmlərin koddan gəldiyini göstərir.

### Layihə müəllifi

Layihənin bütün təlim, emal, qiymətləndirmə, UI və Azərbaycan report hissələri **Məhdi Tağızadə** tərəfindən hazırlanmışdır.
