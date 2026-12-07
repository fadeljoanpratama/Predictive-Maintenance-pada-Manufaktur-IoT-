
from pyspark.sql import SparkSession
import os

spark = (
    SparkSession.builder
    .appName("TestHadoopWindows")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    path = os.path.abspath(
        "predictive_maintenance_spark_model/metadata/part-00000-737241a3-dc2f-4349-aae6-7675fdbc0982-c000.txt"
    )

    print("Menguji file:", path)

    df = spark.read.text(path)
    df.show(truncate=False)

    print("BERHASIL: Spark dapat membaca file lokal.")

except Exception as e:
    print("GAGAL membaca file:")
    print(type(e).__name__)
    print(str(e)[:1500])

finally:
    spark.stop()
