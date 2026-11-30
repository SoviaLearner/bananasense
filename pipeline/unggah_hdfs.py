"""Langkah 1 — simpan dataset citra mentah (belum di-preprocessing) ke HDFS.

Struktur di HDFS:
    <HDFS_RAW_DIR>/train/<kelas>/*.jpg
    <HDFS_RAW_DIR>/test/<kelas>/*.jpg

Jalankan dari root project:
    python -m pipeline.unggah_hdfs
"""
from .config import CLASS_NAMES, HDFS_RAW_PATH, LOCAL_DATA_DIR
from .spark_util import get_spark, hadoop_fs


def main():
    spark = get_spark("bananasense-unggah-hdfs")
    fs, Path = hadoop_fs(spark)
    raw = Path(HDFS_RAW_PATH)
    if fs.exists(raw):
        fs.delete(raw, True)
    fs.mkdirs(raw)
    for split in ("train", "test"):
        src = LOCAL_DATA_DIR / split
        if not src.exists():
            raise SystemExit(f"Folder tidak ditemukan: {src}")
        fs.copyFromLocalFile(False, True, Path(src.resolve().as_uri()), Path(f"{HDFS_RAW_PATH}/{split}"))

    print(f"Citra mentah tersimpan di {HDFS_RAW_PATH}")
    total = 0
    for split in ("train", "test"):
        for cls in CLASS_NAMES:
            it = fs.listFiles(Path(f"{HDFS_RAW_PATH}/{split}/{cls}"), False)
            n = size = 0
            while it.hasNext():
                st = it.next()
                if st.getPath().getName().lower().endswith((".jpg", ".jpeg", ".png")):
                    n += 1
                    size += st.getLen()
            total += n
            print(f"  {split:<5} {cls:<16} {n:>4} file  {size / 1e6:6.2f} MB")
    print(f"Total: {total} citra")
    spark.stop()


if __name__ == "__main__":
    main()
