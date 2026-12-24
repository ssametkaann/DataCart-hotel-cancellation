# DataCart — Otel Rezervasyon İptali Tahmini

**FET445 Veri Madenciliği · Final Projesi · Rota: Sınıflandırma**

| | |
|---|---|
| Ekip | DataCart |
| Üyeler | Emir Ali Karakaya (23040101023), Samet Kaan Temiz (23040101084) |
| Veri seti | [Hotel Booking Demand](https://www.kaggle.com/jessemostipak/hotel-booking-demand) (Antonio vd., 2019, CC BY 4.0) |
| Sunum videosu | _YouTube bağlantısı eklenecek_ |

## Araştırma sorusu
Rezervasyon yapıldığı anda bilinen bilgilerle (rezervasyon-sonrası bilgiler ve hedefi ele veren sütunlar hariç) bir rezervasyonun iptal edilip edilmeyeceği (`is_canceled`) ne kadar doğru tahmin edilebilir; k-NN, lojistik regresyon, karar ağacı ve Random Forest bu soruda birbirine göre nasıl performans gösterir?

## Ortak protokol (tüm üyeler için aynı — hocanın değerlendirme ölçütleri)
- **Veri hazırlığı:** `reservation_status` ve `reservation_status_date` (hedef sızıntısı) atılır; tam tekrar satırlar silinir (≈ 87 bin benzersiz satır).
- **Bölme:** `random_state=42`, `is_canceled`'a göre **katmanlı** tek eğitim/test bölmesi (%85 / %15). Test indeksleri `data/split/test_index.csv` içinde saklanır.
- **Çapraz doğrulama:** 5 katlı `StratifiedKFold` (tohum 42). Imputing, ölçekleme, kodlama ve öznitelik seçimi `Pipeline` içinde, yalnızca eğitim katlarında öğrenilir. Dengesizlik `class_weight` ile katlarda ele alınır.
- **Ölçütler:** PR-AUC (**birincil**), ROC-AUC, iptal sınıfının duyarlılığı (recall), makro F1. ÇD sonuçları ortalama ± ss.
- **Modeller (her üye):** Dummy → lojistik regresyon, karar ağacı, k-NN → Random Forest, Extra Trees, HistGradientBoosting. Hiperparametreler yalnızca eğitim verisinde `RandomizedSearchCV` ile ayarlanır; test kümesi en sonda bir kez kullanılır.
- **Bireysel adım (öznitelik seçimi):** Emir Ali → filtre (karşılıklı bilgi); Samet Kaan → gömülü (L1). Tüm özniteliklerin kullanıldığı küme ortak referanstır.
- **Ek analizler (raporda):** rezervasyon-sonrası sütunlar çıkarılınca sonuç, tekrarlı satırlar atılmadan sonuç, zamansal test (son dönem), alt grup performansı (Portekiz/diğer, müşteri tipi).

## Yapı
```
data/        Ham veri (depoda yok, bkz. data/README.md) ve data/split/test_index.csv
src/         prepare_data.py (ortak bölme) · common.py (ön işleme, ÇD, ölçütler, modeller)
notebooks/   01_veri_ve_eda · 02_Emir_filtre_MI · 03_Samet_gomulu_L1
results/     Tablolar (CSV) ve grafikler
reports/     Proje önerisi ve final raporu
```

## Çalıştırma sırası
```bash
pip install -r requirements.txt
# 1) hotel_bookings.csv dosyasını data/ klasörüne koyun
python src/prepare_data.py            # data/processed/train.csv ve test.csv
# 2) Not defterlerini sırayla çalıştırın (tohum = 42, göreli yollar)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_veri_ve_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_Emir_filtre_MI.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_Samet_gomulu_L1.ipynb
```
Her modelleme defteri ~1–1,5 saat sürer (2 çekirdek). Hızlı duman testi için `DATACART_QUICK=1` ortam değişkeni (küçük alt örnek; **sonuçlar raporda kullanılmaz**).

## Kaynakça
1. N. Antonio, A. de Almeida, L. Nunes, "Hotel booking demand datasets," *Data in Brief*, vol. 22, pp. 41–49, 2019, doi:10.1016/j.dib.2018.11.126.
2. F. Pedregosa vd., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.
