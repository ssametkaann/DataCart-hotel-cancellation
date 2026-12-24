"""Ortak veri hazırlığı ve ORTAK eğitim/test bölmesi (tüm ekip üyeleri için aynı).

Kullanım:  python src/prepare_data.py
Girdi   :  data/hotel_bookings.csv
Çıktı   :  data/processed/train.csv, data/processed/test.csv,
           data/split/test_index.csv  (depoya eklenir: bölmenin kanıtı)

Adımlar:
1) Hedefi ele veren sütunlar atılır (reservation_status, reservation_status_date).
2) Tam tekrar eden satırlar silinir. (Aynı rezervasyonun hem eğitimde hem testte
   bulunup sonucu şişirmesini önlemek için bölmeden ÖNCE yapılır.)
3) Katmanlı (is_canceled'a göre), sabit random_state ile tek bir eğitim/test bölmesi.

Imputing, ölçekleme, kodlama, öznitelik seçimi burada YAPILMAZ; bunlar
Pipeline içinde, yalnızca eğitim katlarında öğrenilir (bkz. src/common.py).
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "hotel_bookings.csv"
OUT = ROOT / "data" / "processed"
SPLIT = ROOT / "data" / "split"
TARGET = "is_canceled"
LEAKAGE = ["reservation_status", "reservation_status_date"]
SEED = 42
TEST_SIZE = 0.15


def main() -> None:
    df = pd.read_csv(RAW)
    print(f"Ham veri: {df.shape}")
    df = df.drop(columns=LEAKAGE)
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Tekrar satır silindi: {n0 - len(df)} -> {len(df)} satır")

    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)
    train, test = train.sort_index(), test.sort_index()
    print(f"train: {len(train)} (iptal oranı {train[TARGET].mean():.4f})")
    print(f"test : {len(test)} (iptal oranı {test[TARGET].mean():.4f})")

    OUT.mkdir(parents=True, exist_ok=True)
    SPLIT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)
    pd.Series(test.index, name="row_index_after_dedup").to_csv(
        SPLIT / "test_index.csv", index=False)


if __name__ == "__main__":
    main()
