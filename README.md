# DataCart — Otel Rezervasyon İptali Tahmini

**FET445 Veri Madenciliği · Final Projesi · Rota: Sınıflandırma**

| | |
|---|---|
| Ekip | DataCart |
| Üyeler | Emir Ali Karakaya (23040101023), Samet Kaan Temiz (23040101084) |
| Veri seti | [Hotel Booking Demand](https://www.kaggle.com/jessemostipak/hotel-booking-demand) (Antonio vd., 2019, CC BY 4.0), `data/hotel_bookings.csv` |
| Sunum videosu | [YouTube](https://www.youtube.com/watch?v=9PUU-1rFvMM) · `.mp4` dosyası `reports/` klasöründe |
| Rapor ve sunum | `reports/` klasöründe (PDF ve PowerPoint) |

## Araştırma sorusu
Rezervasyon anında bilinen bilgilerle bir otel rezervasyonunun iptal edilip edilmeyeceği (`is_canceled`, 1 = iptal) ne kadar doğru tahmin edilebilir?

**Başarı ölçütü:** Test PR-AUC, çoğunluk sınıfı temel modelinden en az 0,15 yüksek olmalı. Eğitimde seçilen bir eşikte duyarlılık ≥ 0,70 iken kesinlik ≥ 0,50 olmalı.

## Ortak protokol (iki üye için aynı, `src/common.py`)
- `reservation_status` ve `reservation_status_date` hedefi sızdırdığı için atılır. 32.252 tam tekrar satır bölmeden önce silinir. Kalan: 87.138 satır, iptal oranı %27,3.
- Veri `is_canceled`'a göre katmanlı olarak %85 eğitim / %15 test bölünür (tohum 42). Test indeksleri `data/split/test_index.csv` dosyasındadır.
- Eğitim verisinde 5 katlı `StratifiedKFold` (tohum 42) kullanılır. Eksik değer doldurma, ölçekleme, one-hot kodlama ve öznitelik seçimi `Pipeline` içinde, yalnızca eğitim katlarında öğrenilir. Dengesizlik için `class_weight="balanced"` kullanılır.
- Ölçütler: PR-AUC (birincil), ROC-AUC, iptal sınıfının duyarlılığı ve makro F1. Hepsi ÇD ortalama ± ss olarak verilir. Test kümesi en sonda, en iyi iki model için bir kez kullanılır.
- Modeller: Dummy, lojistik regresyon, karar ağacı, k-NN, Random Forest, Extra Trees ve HistGradientBoosting. Hiperparametreler `RandomizedSearchCV` ile seçilir.
- **Bireysel adım (öznitelik seçimi):** Emir Ali'nin yolu filtre (karşılıklı bilgi, k=30). Samet Kaan'ın yolu gömülü (L1 lojistik regresyon). Tüm özniteliklerin kullanıldığı küme ortak referanstır.

## Yapı
```
data/        hotel_bookings.csv (ham veri) ve split/test_index.csv
src/         prepare_data.py (ortak bölme) · common.py (ön işleme, ÇD, ölçütler, modeller)
             precision_check.py (kesinlik/eşik kontrolü) · rapor_sekilleri.py (rapordaki Şekil 1–3)
notebooks/   Defterler (adlar yönergeye göre, eşleşme aşağıda)
results/     Tablolar (CSV) ve figures/
reports/     Proje önerisi, final raporu (PDF), sunum (PPTX) ve sunum videosu (MP4)
```

### Defterler
Dosya adları yönergedeki kurala göre defteri yazan üyenin adıyla başlar. Raporda defterlere kısa numaralarıyla atıf yapılır:

| Raporda | Dosya | İçerik |
|---|---|---|
| 01 | `SametKaanTemiz_23040101084_DataCart_FET445_1.ipynb` | Veri tanıma, veri sözlüğü ve EDA |
| 02 | `EmirAliKarakaya_23040101023_DataCart_FET445_1.ipynb` | Emir: filtre seçimi (karşılıklı bilgi, k=30) ile modelleme |
| 02b | `EmirAliKarakaya_23040101023_DataCart_FET445_2.ipynb` | Emir: MI için k duyarlılığı ve kat kararlılığı |
| 03 | `SametKaanTemiz_23040101084_DataCart_FET445_2.ipynb` | Samet: gömülü seçim (L1 lojistik regresyon) ile modelleme |
| 04 | `SametKaanTemiz_23040101084_DataCart_FET445_3.ipynb` | Ek analizler: rezervasyon sonrası sütunlar, tekrarlar, zamansal test, alt gruplar |
| 05 | `SametKaanTemiz_23040101084_DataCart_FET445_4.ipynb` | Samet: hata analizi ve permütasyon önemi |

## Çalıştırma
Python 3.10–3.13 gerekir. Sürümler `requirements.txt` dosyasında sabittir (scikit-learn 1.7.2). scikit-learn 1.10 ve sonrasında L1 hücresi çalışmaz.
```bash
pip install -r requirements.txt
python src/prepare_data.py                 # data/processed/train.csv ve test.csv
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 SametKaanTemiz_23040101084_DataCart_FET445_1.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 EmirAliKarakaya_23040101023_DataCart_FET445_1.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 SametKaanTemiz_23040101084_DataCart_FET445_2.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 EmirAliKarakaya_23040101023_DataCart_FET445_2.ipynb   # 02b: 02 ve 03'ün sonuç dosyalarını okur
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 SametKaanTemiz_23040101084_DataCart_FET445_3.ipynb
python ../src/precision_check.py samet_gomulu_L1
python ../src/precision_check.py emir_filtre_MI
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 SametKaanTemiz_23040101084_DataCart_FET445_4.ipynb   # 05: precision_check'in yazdığı eşiği okur
python ../src/rapor_sekilleri.py           # raporun Şekil 1–3 görselleri
```
Süreler (dizüstü bilgisayar): her modelleme defteri makineye ve seçiciye göre 1,5–4 saat, ek analizler 5–10 dakika, kesinlik kontrolü yaklaşık 5 dakika. Hızlı deneme için `DATACART_QUICK=1` ortam değişkeni küçük bir alt örnekle çalışır. Bu modun **sonuçları raporda kullanılmaz**.

## Kaynakça
1. N. Antonio, A. de Almeida, L. Nunes, "Hotel booking demand datasets," *Data in Brief*, vol. 22, pp. 41–49, 2019, doi:10.1016/j.dib.2018.11.126.
2. F. Pedregosa vd., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.
