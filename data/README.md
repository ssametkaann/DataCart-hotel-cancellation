# Veri

`hotel_bookings.csv` dosyası bu klasörde (16 MB, 119.390 satır × 32 sütun).

- Kaynak: https://www.kaggle.com/jessemostipak/hotel-booking-demand
- Orijinal makale: Antonio, Almeida, Nunes, "Hotel booking demand datasets", *Data in Brief* 22:41–49, 2019 (CC BY 4.0), doi:10.1016/j.dib.2018.11.126

`python src/prepare_data.py` çalıştırıldığında `data/processed/` altında `train.csv` ve `test.csv` üretilir (depoya eklenmez). Ortak test bölmesinin kanıtı `split/test_index.csv` dosyasıdır.
