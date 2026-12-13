# Veri sözlüğü

Kaynak: [Mobile Price Classification - Abhishek Sharma / Kaggle](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification).
Dosyaların SHA-256 özetleri `source_verification.json` içinde.
Birimler veri setinin yaygın sütun açıklamalarından. Fiyat gruplarının kaç para olduğu kaynakta yazmıyor.

| Sütun | Anlam / birim |
|---|---|
| battery_power | Batarya kapasitesi (mAh) |
| blue | Bluetooth: 0 yok, 1 var |
| clock_speed | İşlemci saat hızı (GHz) |
| dual_sim | Çift SIM: 0 yok, 1 var |
| fc | Ön kamera çözünürlüğü (MP) |
| four_g | 4G: 0 yok, 1 var |
| int_memory | Dahili bellek (GB) |
| m_dep | Telefon kalınlığı (cm) |
| mobile_wt | Telefon ağırlığı (g) |
| n_cores | İşlemci çekirdek sayısı |
| pc | Arka kamera çözünürlüğü (MP) |
| px_height | Ekranın piksel yüksekliği |
| px_width | Ekranın piksel genişliği |
| ram | RAM kapasitesi (MB) |
| sc_h | Fiziksel ekran yüksekliği (cm) |
| sc_w | Fiziksel ekran genişliği (cm) |
| talk_time | Konuşma süresi (saat) |
| three_g | 3G: 0 yok, 1 var |
| touch_screen | Dokunmatik ekran: 0 yok, 1 var |
| wifi | Wi-Fi: 0 yok, 1 var |
| price_range | Hedef: 0 düşük, 1 orta, 2 yüksek, 3 çok yüksek |
| id | Yalnız etiketsiz test dosyasındaki kimlik; model girdisi değildir |

`sc_w<=0` ve `px_height<=0` değerlerini eksik saydım (benim varsayımım).
`fc=0` veya `pc=0` "kamera yok" olabileceği için eksik saymadım.
CSV dosyalarını değiştirmiyorum, dönüşümlerin hepsi Pipeline içinde.
