"""Langkah 3 — seleksi fitur dengan Recursive Feature Elimination (RFE).

RFE melatih Random Forest, membuang fitur dengan importance terkecil, lalu
mengulanginya sampai tersisa satu fitur. Jumlah fitur yang dipertahankan
tidak dipatok: RFECV (5-fold stratified) mengukur MCC untuk setiap jumlah
fitur 63, 62, ..., 1, lalu dipilih jumlah fitur **terkecil** yang MCC-nya
masih dalam satu standard error dari MCC terbaik (aturan 1-SE). Hasilnya
sekumpulan kecil fitur dengan importance tertinggi yang daya pembedanya
setara dengan memakai lebih banyak fitur.

RFE hanya dilatih pada split "train" agar data validasi dan test tidak bocor.
Hasil disimpan ke PostgreSQL: tabel rfe_kurva, rfe_peringkat, fitur_terpilih.

Jalankan dari root project:
    python -m pipeline.seleksi_rfe
"""
import time

import numpy as np
import pandas as pd
from psycopg2.extras import execute_values
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, RFECV
from sklearn.metrics import accuracy_score, make_scorer, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold

from .config import RFE_CV_FOLDS, RFE_N_FEATURES, RFE_TREES, SEED
from .fitur import FEATURE_GROUPS, FEATURE_NAMES
from .spark_util import pg_conn


def load_features():
    with pg_conn() as conn, conn.cursor() as cur:
        cols = ", ".join(f'f."{n}"' for n in FEATURE_NAMES)
        cur.execute(f"SELECT c.citra_id, c.label_id, c.split, {cols} FROM citra_mentah c "
                    f"JOIN fitur_ekstraksi f USING (citra_id) ORDER BY c.citra_id")
        return pd.DataFrame(cur.fetchall(), columns=["citra_id", "label_id", "split"] + FEATURE_NAMES)


def forest():
    return RandomForestClassifier(n_estimators=RFE_TREES, random_state=SEED, n_jobs=-1)


def rf_val_score(X_tr, y_tr, X_va, y_va):
    pred = forest().fit(X_tr, y_tr).predict(X_va)
    return accuracy_score(y_va, pred), matthews_corrcoef(y_va, pred)


def main():
    t0 = time.time()
    df = load_features()
    tr, va = df[df.split == "train"], df[df.split == "val"]
    X_tr, y_tr = tr[FEATURE_NAMES].values, tr["label_id"].values
    print(f"Data RFE: {len(tr)} citra train x {len(FEATURE_NAMES)} fitur (validasi dan test tidak dipakai)")

    # 1) RFECV: MCC rata-rata 5-fold untuk setiap jumlah fitur
    cv = StratifiedKFold(RFE_CV_FOLDS, shuffle=True, random_state=SEED)
    rfecv = RFECV(forest(), step=1, min_features_to_select=1, cv=cv,
                  scoring=make_scorer(matthews_corrcoef), n_jobs=1).fit(X_tr, y_tr)
    res = rfecv.cv_results_
    curve = pd.DataFrame({"n_fitur": res["n_features"], "mcc_mean": res["mean_test_score"],
                          "mcc_std": res["std_test_score"]}).sort_values("n_fitur").reset_index(drop=True)
    best = curve.loc[curve["mcc_mean"].idxmax()]
    se = best["mcc_std"] / np.sqrt(RFE_CV_FOLDS)
    threshold = best["mcc_mean"] - se
    n_1se = int(curve.loc[curve["mcc_mean"] >= threshold, "n_fitur"].min())
    n_sel = RFE_N_FEATURES or n_1se
    print(f"RFECV: MCC terbaik {best['mcc_mean']:.4f} ± {best['mcc_std']:.4f} pada {int(best['n_fitur'])} fitur; "
          f"ambang 1-SE = {threshold:.4f} -> {n_1se} fitur" + ("" if n_sel == n_1se else f" (dipaksa {n_sel} lewat RFE_N_FEATURES)"))

    # 2) RFE final pada seluruh data train dengan jumlah fitur terpilih -> peringkat lengkap 63 fitur
    rfe = RFE(forest(), n_features_to_select=1, step=1).fit(X_tr, y_tr)
    ranking = pd.DataFrame({"fitur": FEATURE_NAMES, "kelompok": [FEATURE_GROUPS[n] for n in FEATURE_NAMES],
                            "urutan_eliminasi": rfe.ranking_})
    # urutan_eliminasi 1 = bertahan paling akhir (paling penting); fitur dengan urutan <= n_sel terpilih
    ranking["peringkat_rfe"] = np.maximum(ranking["urutan_eliminasi"] - n_sel + 1, 1)
    ranking["terpilih"] = ranking["urutan_eliminasi"] <= n_sel
    selected = ranking[ranking.terpilih].sort_values("urutan_eliminasi")["fitur"].tolist()
    ranking["urutan_kolom"] = ranking["fitur"].map({n: i + 1 for i, n in enumerate(selected)})
    imp = forest().fit(tr[selected].values, y_tr).feature_importances_
    ranking["importance"] = ranking["fitur"].map(dict(zip(selected, imp)))

    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE rfe_peringkat, rfe_kurva; DROP TABLE IF EXISTS fitur_terpilih;")
        execute_values(cur, "INSERT INTO rfe_kurva (n_fitur, mcc_mean, mcc_std, terpilih) VALUES %s",
                       [(int(r.n_fitur), float(r.mcc_mean), float(r.mcc_std), int(r.n_fitur) == n_sel) for r in curve.itertuples()])
        execute_values(cur, "INSERT INTO rfe_peringkat (fitur, kelompok, urutan_eliminasi, peringkat_rfe, terpilih, "
                            "urutan_kolom, importance) VALUES %s",
                       [(r.fitur, r.kelompok, int(r.urutan_eliminasi), int(r.peringkat_rfe), bool(r.terpilih),
                         None if pd.isna(r.urutan_kolom) else int(r.urutan_kolom),
                         None if pd.isna(r.importance) else float(r.importance)) for r in ranking.itertuples()])
        coldefs = ", ".join(f'"{n}" DOUBLE PRECISION NOT NULL' for n in selected)
        cur.execute(f"CREATE TABLE fitur_terpilih (citra_id INTEGER PRIMARY KEY REFERENCES citra_mentah(citra_id), {coldefs});")
        cols = ", ".join(['citra_id'] + [f'"{n}"' for n in selected])
        execute_values(cur, f"INSERT INTO fitur_terpilih ({cols}) VALUES %s",
                       [tuple(r) for r in df[["citra_id"] + selected].astype(object).itertuples(index=False)])
        cur.execute("SELECT count(*) FROM fitur_terpilih")
        n_rows = cur.fetchone()[0]

    print(f"\nRFE memilih {len(selected)} dari {len(FEATURE_NAMES)} fitur; tersimpan di PostgreSQL "
          f"(rfe_kurva, rfe_peringkat, fitur_terpilih: {n_rows} baris)")
    print(ranking.groupby("kelompok").agg(total=("fitur", "size"), terpilih=("terpilih", "sum")).to_string())
    print("\nFitur terpilih (urut dari yang paling akhir dieliminasi):")
    for n in selected:
        r = ranking.set_index("fitur").loc[n]
        print(f"  {int(r.urutan_kolom):>2}. {n:<24} {r.kelompok:<14} importance {r.importance:.3f}")

    # Pemeriksaan: apakah fitur terpilih mempertahankan daya pembeda 63 fitur? (data validasi, belum dilihat RFE)
    acc63, mcc63 = rf_val_score(X_tr, y_tr, va[FEATURE_NAMES].values, va["label_id"].values)
    accs, mccs = rf_val_score(tr[selected].values, y_tr, va[selected].values, va["label_id"].values)
    print(f"\nRandom Forest di data validasi: 63 fitur -> akurasi {acc63:.4f}, MCC {mcc63:.4f} | "
          f"{len(selected)} fitur -> akurasi {accs:.4f}, MCC {mccs:.4f}")
    print(f"Selesai dalam {time.time() - t0:.1f} detik")


if __name__ == "__main__":
    main()
