# FiyatPusulası

**Talha Şener - 2400006177**

Yapay zeka dersi projem. Problem türü olarak **sınıflandırma (tablo verisi)** seçtim: telefonun donanım özelliklerine bakıp hangi fiyat grubunda olduğunu tahmin ediyorum (0 düşük, 1 orta, 2 yüksek, 3 çok yüksek).

Sıra şöyle: veriyi ayırdım, ön işleme yaptım, üç model eğittim, sonuçları karşılaştırdım ve modellerin hangi özelliklere baktığını inceledim.

Modeli test sonucuna göre değil, eğitim verisindeki 5 katlı çapraz doğrulamaya göre seçtim: **MLP (yapay sinir ağı)**, testte %97,75 doğruluk.

## Nereden bakılır?

- Rapor: `outputs/pdf/Yapay_Zeka_Proje_Raporu.pdf`
- Notebook (çalıştırılmış hali): `Telefon_Fiyat_Projesi.ipynb`
- Kodlar: `src/` klasörü

## Veri ve ön işleme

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
| Lojistik Regresyon | 0.9650 | 0.9800 | 0.9800 |
| LightGBM | 0.9044 | 0.9500 | 0.9499 |
| MLP | 0.9662 | 0.9775 | 0.9776 |

Lojistik Regresyon ile MLP arasındaki fark çok küçük (testte 392'ye 391 doğru tahmin), yani ikisi pratikte eşit. Bence sebebi fiyat sınıfının RAM ile neredeyse doğrusal bir ilişkisi olması.

Sınıflandırmada ayrıca precision, recall, ROC-AUC, PR-AUC ve Log-Loss hesapladım; hepsi raporda. Feature Importance için SHAP ve Permutation Importance kullandım; en etkili özellik RAM.

## Çalıştırma

Windows'ta `CALISTIR.bat` dosyasına çift tıklamak yeterli. Elle yapmak için (Python 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe -m pytest -q
```

Kaydedilen modelle yeni tahmin almak için:

```powershell
.\.venv\Scripts\python.exe predict.py --input data/test.csv --output outputs/tables/yeni_tahminler.csv
```

## Klasörler

```text
data/       CSV dosyaları ve veri sözlüğü
src/        preprocessing.py (ön işleme), project.py (eğitim ve analiz), reporting.py (PDF)
outputs/    rapor, grafikler, tablolar ve kaydedilmiş modeller
tests/      veri sızıntısı ve sonuç kontrolü testleri
run.py      her şeyi baştan çalıştırır
predict.py  kayıtlı modelle tahmin
verify_source.py  telefon verisini Kaggle'daki dosyayla karşılaştırır
```

## Kaynak notu

Telefon verisinin lisansı Kaggle'da "Unknown" görünüyor. Verinin gerçek piyasadan mı toplandığı yoksa üretilmiş mi olduğu da belli değil, o yüzden sonuçları gerçek piyasaya genellemiyorum.
