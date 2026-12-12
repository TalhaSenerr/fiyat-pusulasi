# FiyatPusulası

**Talha Şener - 2400006177**

Yapay zeka dersi projem. İki tane problem seçtim:

1. **Telefon fiyat sınıfı (sınıflandırma):** Telefonun özelliklerine bakıp hangi fiyat grubunda olduğunu tahmin ediyorum.
2. **Konut fiyatı (regresyon):** Bölgenin bilgilerine bakıp medyan konut fiyatını tahmin ediyorum.

İki problemde de aynı sırayla gittim: veriyi ayırdım, ön işleme yaptım, üç model eğittim, sonuçları karşılaştırdım ve modelin hangi özelliklere baktığını inceledim.

| Problem | Veri | Modeller | En iyi model (test) |
|---|---|---|---|
| Telefon fiyat sınıfı | Kaggle Mobile Price, 2.000 telefon | Lojistik Regresyon, LightGBM, MLP | Lojistik Regresyon, %97 doğruluk |
| Konut fiyatı | Kaggle California Housing, 20.640 bölge | Ridge, Random Forest, MLP | Random Forest, RMSE 51.045 $, R² 0,801 |

Modeli test sonucuna göre değil, eğitim verisindeki 5 katlı çapraz doğrulamaya göre seçtim. Test verisini model seçerken kullanmadım.

## Nereden bakılır?

- Rapor: `outputs/pdf/Yapay_Zeka_Proje_Raporu.pdf`
- Notebook (çalıştırılmış hali): `Telefon_Fiyat_Projesi.ipynb`
- Kodlar: `src/` klasörü

## Problem 1: telefon fiyatı

Veri: [Mobile Price Classification](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification). `train.csv` içinde 2.000 telefon, 20 özellik ve `price_range` hedefi var (0 düşük, 1 orta, 2 yüksek, 3 çok yüksek). Her sınıfta 500 telefon var. `test.csv` içinde hedef olmadığı için başarıyı ondan ölçemedim; `train.csv` verisinden 400 telefonu test için ayırdım.

Yaptığım ön işleme:

- `px_height` ve `sc_w` sütunlarında 0 olan değerleri eksik saydım (ekran genişliği 0 olamaz). Bu benim varsayımım.
- Eksikleri sayısal sütunlarda medyanla, 0/1 sütunlarında en sık değerle doldurdum.
- Aykırı değerleri 3×IQR sınırında kırptım, sayısal sütunları StandardScaler ile ölçekledim.
- 0/1 sütunları zaten kodlu olduğu için One-Hot yapmadım. Sınıflar dengeli olduğu için SMOTE de kullanmadım.
- Bütün bunlar Pipeline içinde. Böylece test verisinin bilgisi eğitime karışmıyor.

Sonuçlar:

| Model | CV macro F1 | Test doğruluk | Test macro F1 |
|---|---:|---:|---:|
| Lojistik Regresyon | 0.9587 | 0.9700 | 0.9700 |
| LightGBM | 0.9044 | 0.9500 | 0.9499 |
| MLP | 0.9537 | 0.9550 | 0.9549 |

En basit model en iyi sonucu verdi. Bence sebebi, fiyat sınıfının RAM ile neredeyse doğrusal bir ilişkisi olması.

## Problem 2: konut fiyatı

Veri: [California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices), `data/housing.csv`. 1990 nüfus sayımından geliyor, bugünkü fiyatları göstermez.

Yaptığım ön işleme:

- `total_bedrooms` sütunundaki 207 boş hücreyi medyanla doldurdum.
- Toplam oda, yatak odası ve nüfus birbirine çok bağlıydı (VIF 36 civarı). Bunları hane ve oda başına orana çevirdim. Sonrasında enlem ve boylam dışındakiler 2'nin altına indi.
- Çarpık sütunların ve fiyatın logaritmasını aldım.
- Aykırı değerleri kırptım, RobustScaler ile ölçekledim, `ocean_proximity` sütununa One-Hot uyguladım.

Sonuçlar:

| Model | CV RMSE ($) | Test RMSE ($) | MAE ($) | MAPE | R² | Düzeltilmiş R² |
|---|---:|---:|---:|---:|---:|---:|
| Ridge | 65.146 | 66.981 | 45.624 | %24,3 | 0,658 | 0,657 |
| Random Forest | 51.418 | 51.045 | 31.950 | %16,8 | 0,801 | 0,801 |
| MLP | 53.454 | 54.430 | 36.009 | %19,2 | 0,774 | 0,773 |

Pahalı bölgelerde hata daha büyük. Veride fiyatlar 500.001 $'da kesilmiş olduğu için model o bölgeleri iyi öğrenemiyor.

## Çalıştırma

Windows'ta `CALISTIR.bat` dosyasına çift tıklamak yeterli. Elle yapmak için (Python 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe -m pytest -q
```

Kaydedilen modelle yeni tahmin almak için (Problem 1):

```powershell
.\.venv\Scripts\python.exe predict.py --input data/test.csv --output outputs/tables/yeni_tahminler.csv
```

## Klasörler

```text
data/       CSV dosyaları ve veri sözlüğü
src/        preprocessing.py, project.py (Problem 1), regression.py (Problem 2), reporting.py (PDF)
outputs/    rapor, grafikler, tablolar ve kaydedilmiş modeller
tests/      veri sızıntısı ve sonuç kontrolü testleri
run.py      her şeyi baştan çalıştırır
predict.py  kayıtlı modelle tahmin
verify_source.py  telefon verisini Kaggle'daki dosyayla karşılaştırır
```

## Kaynak notu

Telefon verisinin lisansı Kaggle'da "Unknown" görünüyor. Verinin gerçek piyasadan mı toplandığı yoksa üretilmiş mi olduğu da belli değil, o yüzden sonuçları gerçek piyasaya genellemiyorum.
