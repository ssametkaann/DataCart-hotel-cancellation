"""Ortak protokol: veri yükleme, öznitelik türetme, ön işleme, ÇD, ölçütler, modeller.

Tüm üyeler bu modülü kullanır; böylece bölme, ölçütler ve ön işleme AYNI olur.
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_SPLITS = 5
TARGET = "is_canceled"
# Hızlı duman testi: DATACART_QUICK=1  (küçük alt örnek, az deneme). Gerçek çalıştırmada KAPALI olmalı.
QUICK = os.environ.get("DATACART_QUICK") == "1"

# ---- Ölçütler (birincil: PR-AUC) -------------------------------------------------
SCORING = {
    "pr_auc": "average_precision",   # BİRİNCİL: iptal (pozitif) sınıfı için PR-AUC
    "roc_auc": "roc_auc",
    "recall": "recall",              # iptal sınıfının duyarlılığı
    "f1_macro": "f1_macro",
}
PRIMARY = "pr_auc"

# ---- Öznitelik grupları (29 aday girdi + türetilenler) ---------------------------
NUMERIC = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
           "children", "babies", "previous_cancellations", "previous_bookings_not_canceled",
           "booking_changes", "days_in_waiting_list", "adr", "required_car_parking_spaces",
           "total_of_special_requests", "arrival_date_year", "arrival_date_week_number",
           "arrival_date_day_of_month", "arrival_month_num", "total_nights", "total_guests",
           "room_type_changed", "is_repeated_guest"]
CATEGORICAL = ["hotel", "arrival_date_month", "meal", "country", "market_segment",
               "distribution_channel", "reserved_room_type", "assigned_room_type",
               "deposit_type", "agent", "company", "customer_type"]
# Rezervasyon SONRASI oluşan olası sütunlar (duyarlılık analizinde çıkarılır)
POST_BOOKING = ["booking_changes", "required_car_parking_spaces",
                "total_of_special_requests", "room_type_changed", "assigned_room_type"]

_MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], 1)}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Durumsuz (satır bazlı) öznitelik türetme: veriden bir şey öğrenmez, sızıntı yaratmaz."""
    df = df.copy()
    df["arrival_month_num"] = df["arrival_date_month"].map(_MONTHS)
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df[["adults", "children", "babies"]].fillna(0).sum(axis=1)
    df["room_type_changed"] = (df["reserved_room_type"] != df["assigned_room_type"]).astype(int)
    for c in ("agent", "company"):  # sayısal kimlik -> kategori
        df[c] = df[c].astype("Int64").astype(str).replace("<NA>", np.nan)
    return df


def load_train_test():
    """Ortak eğitim ve test kümelerini döndürür: X_train, y_train, X_test, y_test."""
    tr = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    te = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    if QUICK:
        tr = tr.sample(6000, random_state=SEED)
    tr, te = add_features(tr), add_features(te)
    return tr.drop(columns=TARGET), tr[TARGET], te.drop(columns=TARGET), te[TARGET]


def make_preprocessor(drop=()):
    """Ortak temizleme + kodlama. Pipeline içinde ve yalnızca eğitim katında öğrenilir."""
    num = [c for c in NUMERIC if c not in drop]
    cat = [c for c in CATEGORICAL if c not in drop]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=100, sparse_output=False))]), cat),
    ])


def cv():
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def make_pipeline(model, selector=None, drop=()):
    steps = [("prep", make_preprocessor(drop))]
    if selector is not None:
        steps.append(("select", selector))
    steps.append(("model", model))
    return Pipeline(steps)


# ---- Modeller: kukla -> temel -> topluluk ----------------------------------------
def models():
    return {
        "Dummy (most_frequent)": DummyClassifier(strategy="most_frequent"),
        "Lojistik regresyon": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Karar ağacı": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        "k-NN": KNeighborsClassifier(n_neighbors=25, n_jobs=1),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                                n_jobs=2, random_state=SEED),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, class_weight="balanced",
                                            n_jobs=2, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced",
                                                               random_state=SEED),
    }


# Hiperparametre arama uzayları (yalnızca eğitim verisinde, ÇD içinde aranır)
PARAM_SPACES = {
    "Lojistik regresyon": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "Karar ağacı": {"model__max_depth": [4, 6, 8, 12, 16, None],
                    "model__min_samples_leaf": [1, 5, 20, 50]},
    "k-NN": {"model__n_neighbors": [5, 15, 25, 51], "model__weights": ["uniform", "distance"]},
    "Random Forest": {"model__max_depth": [8, 12, 20, None],
                      "model__min_samples_leaf": [1, 3, 10], "model__max_features": ["sqrt", 0.3]},
    "Extra Trees": {"model__max_depth": [12, 20, None],
                    "model__min_samples_leaf": [1, 3, 10], "model__max_features": ["sqrt", 0.3]},
    "HistGradientBoosting": {"model__learning_rate": [0.03, 0.06, 0.1, 0.2],
                             "model__max_depth": [3, 5, 8, None],
                             "model__min_samples_leaf": [20, 50, 100],
                             "model__l2_regularization": [0.0, 1.0, 10.0]},
}


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}"


def tune_and_cv(name, pipe, X, y, n_iter=8):
    """RandomizedSearchCV (birincil ölçüte göre). ÇD sonuçlarını en iyi ayarda döndürür.
    Arama yalnızca eğitim verisinde yapılır. Dummy için doğrudan ÇD."""
    space = PARAM_SPACES.get(name)
    t0 = time.time()
    if space is None:
        res = cross_validate(pipe, X, y, cv=cv(), scoring=SCORING, return_train_score=True, n_jobs=1)
        best = pipe.fit(X, y); params = {}
        row = {k: (res[f"test_{k}"].mean(), res[f"test_{k}"].std()) for k in SCORING}
        train_primary = res[f"train_{PRIMARY}"].mean()
    else:
        n_iter = 2 if QUICK else min(n_iter, int(np.prod([len(v) for v in space.values()])))
        rs = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=cv(), scoring=SCORING,
                                refit=PRIMARY, return_train_score=True,
                                random_state=SEED, n_jobs=1)
        rs.fit(X, y); best = rs.best_estimator_; params = rs.best_params_
        i = rs.best_index_
        row = {k: (rs.cv_results_[f"mean_test_{k}"][i], rs.cv_results_[f"std_test_{k}"][i])
               for k in SCORING}
        train_primary = rs.cv_results_[f"mean_train_{PRIMARY}"][i]
    secs = time.time() - t0
    return best, params, row, train_primary, secs


def test_scores(fitted, X_test, y_test):
    """Test kümesi: SON adımda, seçilen model(ler) için YALNIZCA BİR KEZ çağrılır."""
    from sklearn.metrics import average_precision_score, roc_auc_score, recall_score, f1_score
    p = fitted.predict_proba(X_test)[:, 1]
    yhat = fitted.predict(X_test)
    return {"pr_auc": average_precision_score(y_test, p), "roc_auc": roc_auc_score(y_test, p),
            "recall": recall_score(y_test, yhat), "f1_macro": f1_score(y_test, yhat, average="macro")}


def results_table(records):
    """records: liste(dict) -> karşılaştırma tablosu (en iyi değer ÇD ortalamasına göre **kalın**)."""
    df = pd.DataFrame(records)
    for k in SCORING:
        best = df[f"{k}_mean"].max()
        df[k] = [("**" + fmt(m, s) + "**") if m == best else fmt(m, s)
                 for m, s in zip(df[f"{k}_mean"], df[f"{k}_std"])]
    cols = ["Model", "Öznitelik alt kümesi", "Öznitelik sayısı"] + list(SCORING) + \
           ["train PR-AUC", "fark (train-ÇD)", "süre (sn)"]
    return df[cols].rename(columns={"süre (sn)": "süre (sn, ayar dahil)"})
