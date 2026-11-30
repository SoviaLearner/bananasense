"""Langkah 2 — ekstraksi 63 fitur numerik secara terdistribusi dengan Spark.

Spark membaca citra mentah langsung dari HDFS (format binaryFile), membagi
pekerjaan ke beberapa partisi, dan setiap executor menjalankan
pipeline/fitur.py pada citra di partisinya (mapInPandas). Hasilnya ditulis
ke PostgreSQL: tabel citra_mentah (metadata + pembagian data) dan
fitur_ekstraksi (63 fitur).

Jalankan dari root project:
    python -m pipeline.ekstraksi_spark
"""
import os
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
from psycopg2.extras import execute_values
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, LongType, StringType, StructField, StructType
from sklearn.model_selection import train_test_split

from .config import CLASS_NAMES, HDFS_RAW_DIR, HDFS_RAW_PATH, PROJECT_ROOT, SEED, SPARK_PARTITIONS, VAL_SIZE
from .fitur import FEATURE_NAMES
from .spark_util import get_spark, pg_conn

OUT_SCHEMA = StructType(
    [StructField("path", StringType()), StructField("ukuran_byte", LongType()),
     StructField("lebar", IntegerType()), StructField("tinggi", IntegerType()),
     StructField("rasio_area_pisang", DoubleType()), StructField("partisi", IntegerType())]
    + [StructField(n, DoubleType()) for n in FEATURE_NAMES]
)


def extract_partition(batches):
    """Dijalankan di executor Spark untuk setiap batch citra dalam satu partisi."""
    from pyspark import TaskContext
    from pipeline.fitur import FEATURE_NAMES, extract_features

    part = TaskContext.get().partitionId()
    for pdf in batches:
        rows = []
        for path, content, length in zip(pdf["path"], pdf["content"], pdf["length"]):
            feats, info = extract_features(bytes(content))
            rows.append({"path": path, "ukuran_byte": int(length), "partisi": part, **info,
                         **dict(zip(FEATURE_NAMES, feats))})
        yield pd.DataFrame(rows, columns=OUT_SCHEMA.fieldNames())


def assign_split(df):
    """test = folder test; folder train dibagi 80:20 stratified (seed 42) seperti src/bananasense/data.py."""
    df["split"] = np.where(df["folder_split"] == "test", "test", "train")
    tr = df[df["folder_split"] == "train"].sort_values(["label_id", "rel_path"])
    _, val_idx = train_test_split(tr.index.values, test_size=VAL_SIZE, random_state=SEED, stratify=tr["label_id"])
    df.loc[val_idx, "split"] = "val"
    return df


def write_postgres(df):
    schema_sql = (PROJECT_ROOT / "pipeline" / "sql" / "schema.sql").read_text()
    feat_cols = ", ".join(f'ADD COLUMN "{n}" DOUBLE PRECISION NOT NULL' for n in FEATURE_NAMES)
    meta_cols = ["citra_id", "rel_path", "hdfs_path", "label", "label_id", "folder_split", "split",
                 "ukuran_byte", "lebar", "tinggi", "rasio_area_pisang"]
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute(schema_sql)
        cur.execute(f"ALTER TABLE fitur_ekstraksi {feat_cols};")
        execute_values(cur, f"INSERT INTO citra_mentah ({', '.join(meta_cols)}) VALUES %s",
                       [tuple(r) for r in df[meta_cols].astype(object).itertuples(index=False)])
        cols = ", ".join(['citra_id'] + [f'"{n}"' for n in FEATURE_NAMES])
        execute_values(cur, f"INSERT INTO fitur_ekstraksi ({cols}) VALUES %s",
                       [tuple(r) for r in df[["citra_id"] + FEATURE_NAMES].astype(object).itertuples(index=False)])
        cur.execute("SELECT split, label, count(*) FROM citra_mentah GROUP BY 1, 2 ORDER BY 1, 2")
        return cur.fetchall()


def main():
    t0 = time.time()
    spark = get_spark("bananasense-ekstraksi-fitur")
    # kirim paket pipeline ke executor
    tmp = tempfile.mkdtemp()
    shutil.make_archive(os.path.join(tmp, "pipeline"), "zip", PROJECT_ROOT, "pipeline")
    spark.sparkContext.addPyFile(os.path.join(tmp, "pipeline.zip"))

    raw = (spark.read.format("binaryFile")
           .option("recursiveFileLookup", "true")
           .option("pathGlobFilter", "*.{jpg,jpeg,png,JPG,JPEG,PNG}")
           .load(HDFS_RAW_PATH)
           .select("path", "content", "length")
           .repartition(SPARK_PARTITIONS))
    n_files = raw.count()
    print(f"Membaca {n_files} citra dari {HDFS_RAW_PATH} -> {raw.rdd.getNumPartitions()} partisi Spark")

    feats = raw.mapInPandas(extract_partition, schema=OUT_SCHEMA).cache()
    per_part = feats.groupBy("partisi").count().orderBy("partisi").toPandas()
    df = feats.drop("partisi").toPandas()
    print("Citra per partisi:", dict(zip(per_part["partisi"], per_part["count"])))
    print(f"Ekstraksi selesai: {len(df)} citra x {len(FEATURE_NAMES)} fitur ({time.time() - t0:.1f} detik)")
    spark.stop()

    # path dari Spark berupa URI lengkap; ambil bagian setelah HDFS_RAW_DIR -> train/<kelas>/<file>
    df["rel_path"] = df["path"].str.split(HDFS_RAW_DIR.rstrip("/") + "/", n=1).str[1]
    parts = df["rel_path"].str.split("/")
    df["folder_split"], df["label"] = parts.str[0], parts.str[1]
    unknown = ~df["label"].isin(CLASS_NAMES)
    if unknown.any():
        raise SystemExit(f"Label tidak dikenal: {df.loc[unknown, 'rel_path'].head().tolist()}")
    df["label_id"] = df["label"].map({c: i for i, c in enumerate(CLASS_NAMES)})
    df["hdfs_path"] = HDFS_RAW_PATH.rstrip("/") + "/" + df["rel_path"]
    df = df.sort_values(["folder_split", "label_id", "rel_path"], ascending=[False, True, True]).reset_index(drop=True)
    df["citra_id"] = np.arange(1, len(df) + 1)
    df = assign_split(df)

    counts = write_postgres(df)
    print("Tersimpan di PostgreSQL: tabel citra_mentah dan fitur_ekstraksi")
    print(pd.DataFrame(counts, columns=["split", "label", "jumlah"]).pivot(index="label", columns="split", values="jumlah")
          .reindex(CLASS_NAMES)[["train", "val", "test"]].to_string())


if __name__ == "__main__":
    main()
