"""Utilitas Spark, HDFS (lewat Hadoop FileSystem API), dan PostgreSQL."""
import os
from contextlib import contextmanager

import psycopg2
from pyspark.sql import SparkSession

from .config import HDFS_URI, PG, SPARK_MASTER


def get_spark(app_name):
    builder = (SparkSession.builder.master(SPARK_MASTER).appName(app_name)
               .config("spark.hadoop.fs.defaultFS", HDFS_URI)
               .config("spark.driver.memory", "2g")
               .config("spark.sql.execution.arrow.pyspark.enabled", "true")
               .config("spark.ui.showConsoleProgress", "false"))
    if os.getenv("SPARK_DRIVER_HOST"):           # wajib bila executor berada di mesin/container lain
        builder = builder.config("spark.driver.host", os.environ["SPARK_DRIVER_HOST"])
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def hadoop_fs(spark):
    """FileSystem Hadoop untuk HDFS_URI (hdfs:// di klaster, file:// untuk pengganti lokal)."""
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    return jvm.org.apache.hadoop.fs.FileSystem.get(jvm.java.net.URI(HDFS_URI), conf), jvm.org.apache.hadoop.fs.Path


@contextmanager
def pg_conn():
    conn = psycopg2.connect(**PG)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
