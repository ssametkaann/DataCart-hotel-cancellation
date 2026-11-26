"""Veri hazırlama: sızıntı sütunlarını at, tekrarları temizle, zamansal test ayrımı yap.

Kullanım:  python src/prepare_data.py
Girdi   :  data/hotel_bookings.csv
Çıktı   :  data/processed/train_dev.csv, data/processed/test.csv

Not: Imputing, ölçekleme, kodlama ve seçim burada YAPILMAZ; bunlar
modelleme aşamasında Pipeline içinde, yalnızca eğitim katlarında öğrenilir.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "hotel_bookings.csv"
OUT = ROOT / "data" / "processed"
TARGET = "is_canceled"
LEAKAGE = ["reservation_status", "reservation_status_date"]  # hedefi doğrudan ele verir
TEST_FRACTION = 0.15  # zaman olarak en son %15 (≈ Haz–Ağu 2017)

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], 1)}


def main() -> None:
    df = pd.read_csv(RAW)
    print(f"Ham veri: {df.shape}")

    df = df.drop(columns=LEAKAGE)

    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Tekrar satır silindi: {n0 - len(df)} -> {len(df)} satır")

    # Zaman sıralaması için varış tarihi (yalnızca ayırma için; modele girdi olarak verilmez)
    df["_arrival"] = pd.to_datetime(dict(
        year=df["arrival_date_year"],
        month=df["arrival_date_month"].map(MONTHS),
        day=df["arrival_date_day_of_month"]))
    df = df.sort_values("_arrival", kind="stable").reset_index(drop=True)

    cut = int(len(df) * (1 - TEST_FRACTION))
    train_dev, test = df.iloc[:cut].copy(), df.iloc[cut:].copy()
    print(f"train_dev: {len(train_dev)} (iptal oranı {train_dev[TARGET].mean():.3f}), "
          f"{train_dev['_arrival'].min().date()} -> {train_dev['_arrival'].max().date()}")
    print(f"test     : {len(test)} (iptal oranı {test[TARGET].mean():.3f}), "
          f"{test['_arrival'].min().date()} -> {test['_arrival'].max().date()}")

    OUT.mkdir(parents=True, exist_ok=True)
    train_dev.drop(columns="_arrival").to_csv(OUT / "train_dev.csv", index=False)
    test.drop(columns="_arrival").to_csv(OUT / "test.csv", index=False)


if __name__ == "__main__":
    main()
