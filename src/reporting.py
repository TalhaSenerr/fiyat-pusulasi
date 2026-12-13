"""Sonuç dosyalarından PDF raporu oluşturur."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib.font_manager as fm
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from .preprocessing import CLASS_NAMES
from .project import MODEL_NAMES

INK = colors.HexColor('#193349')
BLUE = colors.HexColor('#245f91')
PALE = colors.HexColor('#edf3f7')

AD_SOYAD = 'Talha Şener'
OGRENCI_NO = '2400006177'


def build_report(root, results=None):
    root = Path(root)
    if results is None:
        results = json.loads((root / 'outputs/results.json').read_text(encoding='utf-8'))
    pdfmetrics.registerFont(TTFont('Project', fm.findfont('DejaVu Sans')))
    pdfmetrics.registerFont(TTFont('Project-Bold', fm.findfont(fm.FontProperties(family='DejaVu Sans', weight='bold'))))
    pdfmetrics.registerFontFamily('Project', normal='Project', bold='Project-Bold', italic='Project', boldItalic='Project-Bold')
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle('BodyTR', fontName='Project', fontSize=9, leading=14,
                              textColor=INK, spaceAfter=9))
    styles.add(ParagraphStyle('HeadingTR', fontName='Project-Bold', fontSize=18,
                              leading=23, textColor=INK, spaceAfter=15))
    styles.add(ParagraphStyle('SmallTR', fontName='Project', fontSize=7.5, leading=11,
                              textColor=INK, spaceAfter=6))
    styles.add(ParagraphStyle('SubTR', fontName='Project-Bold', fontSize=11,
                              leading=15, textColor=BLUE, spaceAfter=8, spaceBefore=8))
    styles.add(ParagraphStyle('CoverTR', fontName='Project-Bold', fontSize=27,
                              leading=34, textColor=INK, spaceAfter=20))
    story = []
    width = 17.4 * cm
    fig = root / 'outputs/figures'
    tables = root / 'outputs/tables'
    data = results['data']
    model_rows = {x['model']: x for x in results['models']}
    winner = results['selected_by_train_cv']
    def text(value, style='BodyTR'):
        story.append(Paragraph(value, styles[style]))

    def title(value):
        text(value, 'HeadingTR')

    def page(value):
        story.append(PageBreak())
        title(value)

    def image(name, max_height=7.0 * cm, max_width=width):
        item = Image(str(fig / name))
        scale = min(max_width / item.imageWidth, max_height / item.imageHeight)
        item.drawWidth, item.drawHeight = item.imageWidth * scale, item.imageHeight * scale
        item.hAlign = 'CENTER'
        story.append(item)
        story.append(Spacer(1, 7))

    def table(rows, widths=None, font_size=8):
        cells = [[Paragraph(escape(str(cell)), ParagraphStyle(
            f'cell{r}{c}', parent=styles['SmallTR'], fontSize=font_size, leading=font_size+3,
            fontName='Project-Bold' if r == 0 else 'Project',
            textColor=colors.white if r == 0 else INK))
                  for c, cell in enumerate(row)] for r, row in enumerate(rows)]
        item = Table(cells, colWidths=widths, hAlign='LEFT', repeatRows=1)
        item.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), INK),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, PALE]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 7),
            ('RIGHTPADDING', (0, 0), (-1, -1), 7),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LINEBELOW', (0, 0), (-1, 0), 0.6, BLUE),
        ]))
        story.append(item)
        story.append(Spacer(1, 10))

    text('YAPAY ZEKA DERSİ PROJESİ', 'SubTR')
    student = ' | '.join(part for part in [AD_SOYAD, OGRENCI_NO] if part)
    if student:
        text(escape(student), 'SubTR')
    story.append(Spacer(1, 14))
    text('Telefon fiyat sınıfı tahmini', 'CoverTR')
    text('Problem türü: sınıflandırma (tablo verisi)', 'SubTR')
    text('Telefonun donanım özelliklerinden fiyat grubunu tahmin ediyorum. Veriyi ön işledim, üç farklı '
         'model eğittim, sonuçlarını karşılaştırdım ve modellerin hangi özelliklere baktığını SHAP ve '
         'Permutation Importance ile inceledim.')
    table([
        ['', 'Özet'],
        ['Veri', 'Kaggle Mobile Price Classification; 2.000 etiketli telefon'],
        ['Hedef', '4 fiyat grubu (price_range)'],
        ['Bölme', '1.600 eğitim + 400 test, sınıf oranları korunarak, random_state=42'],
        ['Modeller', ', '.join(MODEL_NAMES.values())],
        ['Seçim ölçütü', 'Eğitim verisinde 5 katlı çapraz doğrulama, macro F1'],
        ['Seçilen model', MODEL_NAMES[winner]],
    ], [3.4*cm, 14.0*cm])
    row = model_rows[winner]
    text(f"<b>Kısaca sonuç:</b> {MODEL_NAMES[winner]} test verisinde %{row['accuracy']*100:.2f} doğruluk "
         f"ve {row['f1_macro']:.4f} macro F1 verdi.")

    page('1 | Veri seti özeti')
    text('Veriyi Kaggle’dan aldım. train.csv ve test.csv dosyalarının kaynaktakiyle aynı olduğu '
         'SHA-256 özetleriyle kontrol edildi (data/source_verification.json).')
    table([
        ['Kontrol', 'Bulgular'],
        ['Etiketli veri', '2.000 satır; price_range: 0, 1, 2, 3; her sınıfta 500 örnek'],
        ['Etiketsiz veri', '1.000 satır; id var, price_range yok; performans ölçülmez'],
        ['Ham eksik hücre / tekrar', f"{data['missing_cells_raw']} / {data['duplicates']}"],
        ['Şüpheli sıfır ölçümleri', 'px_height: 2 hücre; sc_w: 180 hücre'],
        ['Hedefin anlamı', 'Fiyat grubu; TL, dolar veya başka bir parasal tutar değil'],
    ], [5.0*cm, 12.4*cm])
    image('data_overview.png', max_height=7.3*cm)
    text('Girdiler: batarya, Bluetooth, işlemci hızı, çift SIM, ön/arka kamera, 4G/3G, dahili '
         'bellek, kalınlık, ağırlık, çekirdek sayısı, piksel boyutları, RAM, fiziksel ekran boyutları, '
         'konuşma süresi, dokunmatik ekran ve Wi-Fi.')
    text('<b>Not:</b> Verinin gerçek piyasadan mı toplandığı yoksa üretilmiş mi olduğu kaynakta '
         'belli değil. Bu yüzden sonuçları gerçek piyasaya genellemiyorum. RAM grafiğini sadece veriyi '
         'tanımak için çizdim.', 'SmallTR')

    page('2 | Ön işleme')
    steps = [
        ('Önce ayırma', 'Veriyi %80 eğitim, %20 test olarak sınıf oranlarını koruyarak ayırdım. '
         'Eğitimde her sınıftan 400, testte her sınıftan 100 telefon var.'),
        ('Şüpheli ölçüm', 'px_height ve sc_w sütunlarında 0 olan değerleri eksik saydım, çünkü ekran ölçüsü '
         '0 olamaz. Bu benim varsayımım. Kamera sütunlarında 0 “kamera yok” olabileceği için dokunmadım.'),
        ('Eksik veri', '14 sayısal sütunu eğitim medyanıyla, 6 tane 0/1 sütunu eğitimdeki en sık değerle '
         'doldurdum.'),
        ('Aykırı değer', 'Sayısal sütunları Q1-3×IQR ve Q3+3×IQR sınırında kırptım. Satır silmedim. '
         'Sınırlar eğitim verisinden geliyor.'),
        ('Ölçeklendirme', 'Sayısal sütunlara StandardScaler uyguladım: z=(x-μ_train)/σ_train. '
         'Ağaç modeli için şart değil ama üç model aynı veriyi görsün istedim.'),
        ('Kodlama ve SMOTE', 'İki değerli sütunlar zaten 0/1 olduğu için One-Hot yapmadım. Sınıflar dengeli '
         'olduğu için SMOTE de gerekmedi.'),
        ('Pipeline ve CV', 'Ön işlemeyi Pipeline içine koydum. Böylece her CV katında sadece o katın eğitim '
         'kısmından öğreniliyor, test verisine sadece uygulanıyor.'),
    ]
    for heading, body in steps:
        text(heading, 'SubTR')
        text(body)
    info = results['preprocessing']['logistic']
    text(f"Eğitimdeki 1.600 telefonda {info['train_imputation_cells']} hücre dolduruldu, "
         f"{info['train_clipped_cells']} hücre kırpıldı. Kırpılan hücre 0 ise sınırın dışında değer "
         'çıkmamış demektir.', 'SmallTR')

    page('3 | Modeller, metrikler ve sonuçlar')
    text('<b>Lojistik Regresyon:</b> Her sınıf için s_k=w_k·x+b_k skoru hesaplıyor, softmax ile '
         'p_k=exp(s_k)/Σ_j exp(s_j) olasılığına çeviriyor ve en yüksek olasılıklı sınıfı seçiyor. '
         'C büyüdükçe ceza azalıyor. C için 0.1, 1, 10, 100 ve 1000 denedim.')
    text('<b>LightGBM:</b> Ağaçları sırayla ekliyor, her yeni ağaç öncekilerin hatasını azaltmaya çalışıyor. '
         '200 ağaç ve 0.05 öğrenme oranı kullandım, num_leaves için 3, 7, 15 ve 31 denedim.')
    text('<b>MLP (yapay sinir ağı):</b> 64 ve 32 nöronlu iki gizli katman. Her nöron girdilerin ağırlıklı '
         'toplamını alıp ReLU uyguluyor, çıkışta softmax dört sınıfın olasılığını veriyor. Ağırlıklar geri '
         'yayılım ve Adam ile öğreniliyor. alpha (L2 cezası) için 0.001, 0.1, 1, 3 ve 10 denedim.')
    table([['Model', 'En iyi ayar', 'CV macro F1 (ort. ± std)']] + [
        [r['name'], str(r['best_params']).replace('model__',''),
         f"{r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}"] for r in results['models']
    ], [4.4*cm, 6.8*cm, 6.2*cm])
    metrics = [
        ('Accuracy', 'accuracy'), ('Precision (macro)', 'precision_macro'),
        ('Recall (macro)', 'recall_macro'), ('F1 (macro)', 'f1_macro'),
        ('ROC-AUC (OvR macro)', 'roc_auc_ovr_macro'),
        ('PR-AUC (OvR macro)', 'pr_auc_ovr_macro'),
        ('Average Precision (macro)', 'average_precision_macro'), ('Log-Loss', 'log_loss'),
    ]
    table([['Bağımsız test metriği', 'Lojistik', 'LightGBM', 'MLP']] + [
        [label] + [f"{model_rows[name][key]:.4f}" for name in MODEL_NAMES]
        for label, key in metrics
    ], [6.3*cm, 3.7*cm, 3.7*cm, 3.7*cm])
    text('Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2PR/(P+R). Macro: dört sınıfın eşit '
         'ağırlıklı ortalaması. OvR: bir sınıf pozitif, kalan üçü negatif. '
         'Log-Loss=-(1/N)Σ log(p_doğru_sınıf); düşük değer daha iyidir.', 'SmallTR')
    text('PR-AUC, her sınıfın precision-recall eğrisinin altındaki alanın (trapez) ortalaması. '
         'Average Precision biraz farklı hesaplandığı için ayrı yazdım. CV’deki ± değeri beş kat '
         'arasındaki standart sapma. Model ve ayar seçiminde test verisini kullanmadım.', 'SmallTR')

    page('4 | Hata matrisi ve sınıf bazlı başarı')
    imgs = []
    for key in MODEL_NAMES:
        item = Image(str(fig / f'confusion_{key}.png'))
        item.drawHeight = item.imageHeight / item.imageWidth * 5.7*cm
        item.drawWidth = 5.7*cm
        imgs.append(item)
    story.append(Table([imgs], colWidths=[5.8*cm]*3))
    story.append(Spacer(1, 12))
    text('Köşegendeki sayılar doğru tahminler, diğer hücreler modelin hangi fiyat gruplarını '
         'karıştırdığını gösteriyor. Testte her sınıftan 100 telefon var.')
    rows = [['Model / gerçek sınıf', 'Precision', 'Recall', 'F1']]
    for key in MODEL_NAMES:
        report = json.loads((tables / f'classification_{key}.json').read_text(encoding='utf-8'))
        for label in CLASS_NAMES:
            r = report[label]
            rows.append([f'{MODEL_NAMES[key]} / {label}', f"{r['precision']:.3f}",
                         f"{r['recall']:.3f}", f"{r['f1-score']:.3f}"])
    table(rows, [8.4*cm, 3*cm, 3*cm, 3*cm])
    text('Sınıfların aslında bir sırası var ama ben normal dört sınıflı problem olarak ele aldım. '
         'F1 hesabında yan sınıfa yapılan hata ile iki sınıf uzağa yapılan hata aynı sayılıyor.', 'SmallTR')

    page('5 | ROC ve precision-recall eğrileri')
    image('roc_curves.png', max_height=10.0*cm)
    text('ROC eğrisi farklı eşiklerde doğru pozitif ve yanlış pozitif oranını gösteriyor. Kesikli '
         'köşegen rastgele tahmin demek. Her çizgi bir sınıfın diğerlerine karşı sonucu.')
    image('pr_curves.png', max_height=10.0*cm)
    text('Precision-recall eğrisi farklı eşiklerde precision ve recall dengesini gösteriyor. Testte '
         'her sınıfın payı 0.25 olduğu için kesikli çizgi referans çizgisi. Tahmin yaparken en yüksek '
         'olasılıklı sınıfı aldım, test verisinde eşik ayarı yapmadım.')

    for number, key in enumerate(MODEL_NAMES, start=6):
        page(f'{number} | SHAP - {MODEL_NAMES[key]}')
        top = results['explanations'][key]['top_features']
        text('SHAP her özelliğin tahmini ortalama değerden ne kadar uzaklaştırdığını gösteriyor: '
             'f_k(x)=E[f_k(X)]+Σ_j φ_j,k. '
             + ('MLP’de katkılar olasılık cinsinden, o yüzden diğer iki modelle büyüklükleri değil '
                'sadece sıralamayı karşılaştırdım.' if key == 'mlp' else
                'Bu modelde katkılar ham sınıf skoru cinsinden. Pozitif değer o sınıfın skorunu artırıyor.'))
        image(f'shap_global_{key}.png', max_height=6.6*cm)
        image(f'shap_summary_{key}_class_3.png', max_height=6.8*cm)
        text('Üstteki grafik 400 test telefonu ve dört sınıf için ortalama mutlak SHAP değeri. Alttaki '
             'grafik “çok yüksek” sınıfına ait: her nokta bir telefon, kırmızı özelliğin yüksek, mavi düşük '
             'olduğunu gösteriyor. Diğer sınıfların grafikleri figures klasöründe.', 'SmallTR')
        text(f"En etkili ilk üç özellik: <b>{', '.join(top[:3])}</b>. "
             f"SHAP toplamı ile model çıktısının en büyük farkı: "
             f"{results['explanations'][key]['additivity_max_error']:.2e}. "
             'Bunu SHAP hesabının model çıktısıyla tuttuğunu görmek için kontrol ettim.', 'SmallTR')

    page('9 | Permutation Importance ve yorum')
    for key in MODEL_NAMES:
        image(f'permutation_{key}.png', max_height=5.5*cm)
    text('Bir sütunun değerlerini test telefonları arasında rastgele karıştırıp macro F1’in ne kadar '
         'düştüğüne baktım. Çok düşüyorsa model o sütuna çok bakıyor demek. 10 kez tekrarladım, grafikte '
         'ortalama ve ±1 standart sapma var.')
    text('Önemi düşük çıkan bir sütun gereksiz olmak zorunda değil, çünkü bilgisi başka bir sütunda da '
         'olabilir. SHAP ile permutation sıralamasının birebir aynı çıkması da gerekmiyor.')
    text('Bu grafikler modelin davranışını anlatıyor, sebep-sonuç kanıtlamıyor. Bir özelliğin önemli '
         'çıkması, onu değiştirince fiyatın da aynı şekilde değişeceği anlamına gelmez.', 'SmallTR')

    page('10 | Hata analizi ve sınırlar')
    for key in MODEL_NAMES:
        prediction = pd.read_csv(tables / f'holdout_predictions_{key}.csv')
        errors = prediction.loc[~prediction.correct]
        adjacent = int(((errors.actual - errors.predicted).abs() == 1).sum())
        wrong = len(errors)
        if wrong:
            pairs = errors.groupby(['actual', 'predicted']).size().sort_values(ascending=False)
            actual, predicted = pairs.index[0]
            text(f"<b>{MODEL_NAMES[key]}:</b> 400 örneğin {400-wrong} tanesi doğru, {wrong} tanesi yanlış. "
                 f"Yanlışların {adjacent} tanesi komşu fiyat grupları arasında. En sık karışıklık: "
                 f"{CLASS_NAMES[actual]} → {CLASS_NAMES[predicted]} ({int(pairs.iloc[0])} örnek).")
        else:
            text(f'<b>{MODEL_NAMES[key]}:</b> 400 örneğin tamamı doğru sınıflandırıldı.')
    text('Sonuç ve sınırlar', 'SubTR')
    correct = ', '.join(f"{r['name']} {round(r['accuracy'] * 400)}" for r in results['models'])
    text(f'Testteki 400 telefonda doğru tahmin sayıları: {correct}.')
    scores = ', '.join(f"{r['name']} {r['cv_f1_mean']:.4f}" for r in results['models'])
    text(f"CV macro F1 sonucuna göre <b>{MODEL_NAMES[winner]}</b> modelini seçtim. CV skorları: {scores}. "
         'Lojistik Regresyon ile MLP arasındaki fark katlar arasındaki standart sapmadan küçük, yani ikisi '
         'pratikte eşit. Bu, verideki ilişkinin büyük ölçüde doğrusal olduğunu düşündürüyor. Sonuçlar tek '
         'bir eğitim/test ayrımına ait ve güncel telefon piyasası için aynı başarıyı garanti etmez. Gerçek '
         'TL fiyatı tahmini bu projede yok.')
    page('11 | Tekrar üretim ve kaynaklar')
    text('Tekrar üretim', 'SubTR')
    text('Python 3.12 ile requirements.txt kurulduktan sonra <b>python run.py</b> her şeyi baştan üretiyor. '
         'Sürümlerin tam listesi requirements-lock.txt içinde. Sonuçlar tekrar aynı çıksın diye '
         'random_state=42 kullandım. Ön işleme ve model birlikte joblib dosyasına kaydediliyor. test.csv '
         'için de tahmin ürettim ama cevapları olmadığı için doğruluğunu bilmiyorum.')
    table([['Bileşen', 'Sürüm']] + [[name, version] for name, version in results['versions'].items()],
          [9*cm, 8.4*cm], font_size=7)
    text('Kaynaklar', 'SubTR')
    for label, url in [
        ('[1] Veri: Abhishek Sharma, Kaggle', 'https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification'),
        ('[2] scikit-learn: metrikler', 'https://scikit-learn.org/stable/modules/model_evaluation.html'),
        ('[3] LightGBM: LGBMClassifier', 'https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html'),
        ('[4] SHAP: TreeExplainer', 'https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html'),
    ]:
        text(f'{label}: <link href="{url}" color="#245f91">{url}</link>', 'SmallTR')
    text('Telefon verisinin lisansı Kaggle’da “Unknown” görünüyor.', 'SmallTR')

    destination = root / 'outputs/pdf/Yapay_Zeka_Proje_Raporu.pdf'
    destination.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(destination), pagesize=(21*cm, 29.7*cm),
                            rightMargin=1.8*cm, leftMargin=1.8*cm,
                            topMargin=1.65*cm, bottomMargin=1.65*cm,
                            title='Telefon Fiyat Sınıfı Tahmini',
                            author=AD_SOYAD or 'Yapay Zeka Dersi Projesi')

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont('Project', 7)
        canvas.setFillColor(INK)
        canvas.drawString(1.8*cm, 1.0*cm, 'Yapay zeka dersi projesi | Telefon fiyat sınıflandırması')
        canvas.drawRightString(19.2*cm, 1.0*cm, str(document.page))
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return destination
