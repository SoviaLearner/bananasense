-- Skema PostgreSQL untuk hasil preprocessing BananaSense.
-- Citra mentah tetap di HDFS; database hanya menyimpan metadata dan fitur numerik.

DROP TABLE IF EXISTS fitur_terpilih;
DROP TABLE IF EXISTS rfe_peringkat;
DROP TABLE IF EXISTS rfe_kurva;
DROP TABLE IF EXISTS fitur_ekstraksi;
DROP TABLE IF EXISTS citra_mentah;

-- Metadata citra mentah yang tersimpan di HDFS
CREATE TABLE citra_mentah (
    citra_id          INTEGER PRIMARY KEY,
    rel_path          TEXT UNIQUE NOT NULL,     -- contoh: train/matang/matang_000.jpg
    hdfs_path         TEXT NOT NULL,            -- alamat lengkap di HDFS
    label             TEXT NOT NULL,
    label_id          SMALLINT NOT NULL,
    folder_split      TEXT NOT NULL,            -- train / test (folder asli)
    split             TEXT NOT NULL,            -- train / val / test (dipakai model)
    ukuran_byte       INTEGER NOT NULL,
    lebar             INTEGER NOT NULL,
    tinggi            INTEGER NOT NULL,
    rasio_area_pisang REAL NOT NULL,
    diekstraksi_pada  TIMESTAMPTZ DEFAULT now()
);

-- 63 fitur hasil ekstraksi Spark (kolom fitur ditambahkan oleh skrip)
CREATE TABLE fitur_ekstraksi (
    citra_id INTEGER PRIMARY KEY REFERENCES citra_mentah(citra_id)
);

-- Kurva RFECV: MCC validasi silang 5-fold untuk setiap jumlah fitur
CREATE TABLE rfe_kurva (
    n_fitur   INTEGER PRIMARY KEY,
    mcc_mean  DOUBLE PRECISION NOT NULL,
    mcc_std   DOUBLE PRECISION NOT NULL,
    terpilih  BOOLEAN NOT NULL          -- jumlah fitur yang dipakai (aturan 1-SE)
);

-- Hasil Recursive Feature Elimination untuk ke-63 fitur
CREATE TABLE rfe_peringkat (
    fitur            TEXT PRIMARY KEY,
    kelompok         TEXT NOT NULL,
    urutan_eliminasi INTEGER NOT NULL,   -- 1 = bertahan paling akhir, 63 = dieliminasi paling awal
    peringkat_rfe    INTEGER NOT NULL,   -- konvensi sklearn: 1 = terpilih, 2 = dieliminasi terakhir, dst.
    terpilih         BOOLEAN NOT NULL,
    urutan_kolom     INTEGER,            -- posisi kolom di tabel fitur_terpilih
    importance       DOUBLE PRECISION    -- importance Random Forest di antara fitur terpilih
);

-- Fitur terpilih hasil RFE (kolom fitur ditambahkan oleh skrip)
CREATE TABLE fitur_terpilih (
    citra_id INTEGER PRIMARY KEY REFERENCES citra_mentah(citra_id)
);
