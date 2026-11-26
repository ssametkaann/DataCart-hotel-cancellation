# Veri

Ham veri depoya eklenmemiştir. Kaggle'dan indirip bu klasöre `hotel_bookings.csv` adıyla koyun:

- Kaynak: https://www.kaggle.com/jessemostipak/hotel-booking-demand
- Orijinal makale: Antonio, Almeida, Nunes, "Hotel booking demand datasets", *Data in Brief* 22:41–49, 2019 (CC BY 4.0), doi:10.1016/j.dib.2018.11.126

Beklenen: 119.390 satır × 32 sütun.

`python src/prepare_data.py` çalıştırıldığında `data/processed/` altında `train_dev.csv` ve `test.csv` üretilir.
