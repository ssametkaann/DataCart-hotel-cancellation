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

## Veri hazırlığı özeti
- `reservation_status` ve `reservation_status_date` sütunları **hedef sızıntısı** nedeniyle atılır.
- Tam tekrar eden satırlar silinir (sızıntı sütunları atıldıktan sonra ≈ 87 bin benzersiz satır kalır).
- Son dönem (≈ %15, Haziran–Ağustos 2017) **zamansal test kümesi** olarak ayrılır ve yalnızca son değerlendirmede bir kez kullanılır.
- Imputing, ölçekleme, kodlama ve öznitelik seçimi `Pipeline` içinde, yalnızca eğitim katlarında öğrenilir.

## Yapı
```
data/        Ham veri (depoda yok, bkz. data/README.md)
src/         Betikler (prepare_data.py: sızıntı sütunları, tekrarlar, zamansal ayırma)
notebooks/   Keşifsel analiz ve modelleme defterleri
results/     Tablolar ve grafikler
reports/     Proje önerisi ve final raporu
```

## Çalıştırma
```bash
pip install -r requirements.txt
# 1) hotel_bookings.csv dosyasını data/ klasörüne koyun
python src/prepare_data.py
```

## Kaynakça
1. N. Antonio, A. de Almeida, L. Nunes, "Hotel booking demand datasets," *Data in Brief*, vol. 22, pp. 41–49, 2019, doi:10.1016/j.dib.2018.11.126.
2. F. Pedregosa vd., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.
