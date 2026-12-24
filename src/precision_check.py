"""Başarı ölçütünün kesinlik koşulu: duyarlılık >= 0,70 iken kesinlik >= 0,50 sağlanıyor mu?

Defterdeki en iyi 2 modeli (ÇD PR-AUC'ye göre) kaydedilen en iyi hiperparametrelerle yeniden kurar.
Eşik YALNIZCA eğitim verisinde seçilir (5 katlı ÇD tahminleri üzerinde, duyarlılık >= 0,70 koşulunu
sağlayan ve kesinliği en yüksek olan eşik). Test kümesi sadece bu eşikle bir kez değerlendirilir.

Kullanım (notebooks klasöründen):
    python ..\\src\\precision_check.py samet_gomulu_L1
    python ..\\src\\precision_check.py emir_filtre_MI
Çıktı: results/<üye>_kesinlik_kontrolu.csv
"""
import ast
import inspect
import sys
import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import cross_val_predict

from common import ROOT, SEED, cv, load_train_test, make_pipeline, models

warnings.filterwarnings("ignore")
RECALL_MIN, PRECISION_MIN = 0.70, 0.50


def l1_selector():
    # sklearn < 1.10: penalty="l1"; sklearn >= 1.10: penalty kaldırıldı, l1_ratio=1 kullanılır
    kw = {"penalty": "l1"} if "penalty" in inspect.signature(LogisticRegression).parameters \
        else {"l1_ratio": 1}
    return SelectFromModel(LogisticRegression(solver="liblinear", C=0.05, class_weight="balanced",
                                              max_iter=1000, **kw), threshold=1e-6)


SELECTORS = {
    "samet_gomulu_L1": l1_selector,
    "emir_filtre_MI": lambda: SelectKBest(partial(mutual_info_classif, random_state=SEED), k=30),
}


def pick_threshold(y, p):
    """Duyarlılık >= RECALL_MIN olan eşikler içinde kesinliği en yüksek olanı seçer."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    ok = rec >= RECALL_MIN
    i = int(np.argmax(np.where(ok, prec, -1)))
    return thr[i], prec[i], rec[i]


def main(member):
    res = ROOT / "results"
    cvr = pd.read_csv(res / f"{member}_cv_results.csv")
    bp = pd.read_csv(res / f"{member}_best_params.csv")
    cvr["_pr"] = cvr["pr_auc"].str.replace("*", "", regex=False).str.split("±").str[0].astype(float)
    top = cvr.sort_values("_pr", ascending=False).head(2)

    X_train, y_train, X_test, y_test = load_train_test()
    rows = []
    for _, r in top.iterrows():
        model, subset = r["Model"], r["Öznitelik alt kümesi"]
        params = ast.literal_eval(bp.loc[(bp["Model"] == model) &
                                         (bp["Öznitelik alt kümesi"] == subset), "params"].iloc[0])
        sel = None if subset.startswith("Tümü") else SELECTORS[member]()
        pipe = make_pipeline(models()[model], selector=sel).set_params(**params)
        print(f"{model} | {subset}: eğitim ÇD tahminleri hesaplanıyor...", flush=True)
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv(), method="predict_proba", n_jobs=1)[:, 1]
        thr, cv_prec, cv_rec = pick_threshold(y_train, oof)
        pipe.fit(X_train, y_train)
        p = pipe.predict_proba(X_test)[:, 1]
        yhat = (p >= thr).astype(int)
        t_prec, t_rec = precision_score(y_test, yhat), recall_score(y_test, yhat)
        d_prec, d_rec = precision_score(y_test, pipe.predict(X_test)), recall_score(y_test, pipe.predict(X_test))
        rows.append({"Model": model, "Öznitelik alt kümesi": subset, "eşik (eğitim ÇD'den)": round(float(thr), 3),
                     "ÇD kesinlik": round(float(cv_prec), 3), "ÇD duyarlılık": round(float(cv_rec), 3),
                     "test kesinlik": round(t_prec, 3), "test duyarlılık": round(t_rec, 3),
                     "test kesinlik (eşik 0,5)": round(d_prec, 3), "test duyarlılık (eşik 0,5)": round(d_rec, 3),
                     "ölçüt sağlandı mı": "Evet" if (t_rec >= RECALL_MIN and t_prec >= PRECISION_MIN) else "Hayır"})
        print(rows[-1], flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(res / f"{member}_kesinlik_kontrolu.csv", index=False)
    print("\nKaydedildi:", res / f"{member}_kesinlik_kontrolu.csv")
    print(out.to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SELECTORS:
        sys.exit("Kullanım: python ..\\src\\precision_check.py samet_gomulu_L1  (veya emir_filtre_MI)")
    main(sys.argv[1])
