"""Raporun Şekil 1, Şekil 2 ve Şekil 3 grafiklerini depodaki verilerden üretir.

- Şekil 1: geliş ayına göre iptal oranı.
- Şekil 2: lead_time aralıklarına ve pazar segmentine göre iptal oranı.
  Şekil 1 ve 2 için yalnızca eğitim kümesi (data/processed/train.csv) okunur.
- Şekil 3: modellere göre ÇD PR-AUC; tüm öznitelikler, L1 (87) ve MI (30).
  Yalnızca 5 katlı ÇD sonuçları (results/*_cv_results.csv) okunur.
Test kümesi kullanılmaz ve hiçbir model eğitilmez.

Önce src/prepare_data.py, 02 ve 03 defterleri çalışmış olmalıdır.
Kullanım (depo kökünden): python src/rapor_sekilleri.py
Çıktı (results/figures/): rapor_sekil1_aylik_iptal.png, rapor_sekil2_iptal_oranlari.png,
rapor_sekil3_modeller.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
HEDEF = "is_canceled"
GRI, MAVI, TURUNCU = "#7F7F7F", "#2E75B6", "#E07B39"

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200})


def virgullu(x, basamak):
    """Ondalık ayırıcı olarak virgül kullanır."""
    return f"{x:.{basamak}f}".replace(".", ",")


def sekil1():
    tr = pd.read_csv(ROOT / "data" / "processed" / "train.csv",
                     usecols=["arrival_date_year", "arrival_date_month", HEDEF])
    ay = pd.to_datetime(tr["arrival_date_year"].astype(str) + "-" + tr["arrival_date_month"], format="%Y-%B")
    oran = 100 * tr.groupby(ay)[HEDEF].mean()
    ortalama = 100 * tr[HEDEF].mean()
    x = np.arange(len(oran))

    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    ax.axhline(ortalama, color=GRI, ls="--", lw=0.9)
    ax.text(3, ortalama + 0.5, f"genel ortalama %{virgullu(ortalama, 1)}", color="#595959", fontsize=7, va="bottom")
    ax.plot(x, oran, color=MAVI, marker="o", ms=3.5, lw=1.5)
    for i in (int(oran.argmin()), int(oran.argmax())):
        ax.annotate(virgullu(oran.iloc[i], 1), (i, oran.iloc[i]), textcoords="offset points",
                    xytext=(6, -3), ha="left", fontsize=7)
    ax.set_xticks(x[::3], oran.index.strftime("%Y-%m")[::3])
    ax.set(title="Geliş ayına göre iptal oranı (eğitim kümesi)", xlabel="Geliş ayı (yıl-ay)",
           ylabel="İptal oranı (%)", ylim=(10, 40), xlim=(-0.6, len(oran) + 0.4))
    fig.tight_layout()
    fig.savefig(FIG / "rapor_sekil1_aylik_iptal.png")
    plt.close(fig)
    return oran


def sekil2():
    tr = pd.read_csv(ROOT / "data" / "processed" / "train.csv",
                     usecols=["lead_time", "market_segment", HEDEF])
    etiketler = ["0–7", "8–30", "31–90", "91–180", "181–365", ">365"]
    aralik = pd.cut(tr["lead_time"], [-1, 7, 30, 90, 180, 365, np.inf], labels=etiketler)
    sol = 100 * tr.groupby(aralik, observed=True)[HEDEF].mean()
    # "Undefined" bir pazar segmenti değildir (eğitim kümesinde 2 satır), bu yüzden çizilmez.
    seg = tr[tr["market_segment"] != "Undefined"]
    sag = 100 * seg.groupby("market_segment")[HEDEF].mean().sort_values()

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
    a.bar(sol.index.astype(str), sol, color=MAVI, width=0.72)
    for i, v in enumerate(sol):
        a.text(i, v + 0.7, virgullu(v, 1), ha="center", va="bottom", fontsize=7)
    a.set(title="lead_time aralığına göre", xlabel="lead_time (gün)", ylabel="İptal oranı (%)", ylim=(0, 46))
    a.tick_params(axis="x", labelsize=7)
    b.barh(sag.index, sag, color=MAVI, height=0.72)
    for i, v in enumerate(sag):
        b.text(v + 0.6, i, virgullu(v, 1), ha="left", va="center", fontsize=7)
    b.set(title="Pazar segmentine göre", xlabel="İptal oranı (%)", xlim=(0, 41))
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG / "rapor_sekil2_iptal_oranlari.png")
    plt.close(fig)
    return sol, sag


def cd_pr_auc(uye):
    """Üyenin ÇD tablosundan (model, Tümü mü) -> (ortalama, ss) sözlüğü."""
    t = pd.read_csv(RES / f"{uye}_cv_results.csv")
    d = t["pr_auc"].str.replace("*", "", regex=False).str.split(" ± ", expand=True).astype(float)
    tumu = t["Öznitelik alt kümesi"].str.startswith("Tümü")
    return {(m, k): (o, s) for m, k, o, s in zip(t["Model"], tumu, d[0], d[1])}


def sekil3():
    samet, emir = cd_pr_auc("samet_gomulu_L1"), cd_pr_auc("emir_filtre_MI")
    ortak = [k for k in samet if k[1]]
    assert all(samet[k] == emir[k] for k in ortak), "Ortak referans satırları iki üyede farklı"
    modeller = ["Lojistik regresyon", "Karar ağacı", "k-NN", "Random Forest", "Extra Trees",
                "HistGradientBoosting"]
    seriler = [("Tüm öznitelikler (181)", GRI, [samet[(m, True)] for m in modeller]),
               ("L1 alt kümesi (87)", MAVI, [samet[(m, False)] for m in modeller]),
               ("MI alt kümesi (30)", TURUNCU, [emir[(m, False)] for m in modeller])]
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    x = np.arange(len(modeller))
    for i, (ad, renk, d) in enumerate(seriler):
        ort, ss = zip(*d)
        ax.bar(x + (i - 1) * 0.27, ort, 0.25, yerr=ss, capsize=2, color=renk, label=ad,
               error_kw={"elinewidth": 0.8, "capthick": 0.8})
    taban = samet[("Dummy (most_frequent)", True)][0]
    ax.axhline(taban, color="black", ls="--", lw=0.9, label=f"Kukla model ({virgullu(taban, 3)})")
    ax.set_xticks(x, ["Lojistik reg.", "Karar ağacı", "k-NN", "Random Forest", "Extra Trees", "HistGB"])
    ax.set(ylabel="ÇD PR-AUC", ylim=(0, 0.9), title="Öznitelik kümesine göre ÇD PR-AUC (5 kat, ortalama ± ss)")
    ax.yaxis.set_major_formatter(lambda v, _: virgullu(v, 1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "rapor_sekil3_modeller.png")
    plt.close(fig)
    return seriler


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    aylik = sekil1()
    print("Şekil 1, ay (%):", {k.strftime("%Y-%m"): round(v, 1) for k, v in aylik.items()})
    sol, sag = sekil2()
    print("Şekil 2, lead_time (%):", sol.round(1).to_dict())
    print("Şekil 2, segment (%):", sag.round(1).to_dict())
    for ad, _, d in sekil3():
        print("Şekil 3,", ad, d)
