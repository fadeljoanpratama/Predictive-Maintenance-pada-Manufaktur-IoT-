
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("PredictiveMaintenanceTest")
    .master("local[*]")
    .getOrCreate()
)

print("Spark berhasil dijalankan!")
print("Versi Spark:", spark.version)

data = [
    ("Machine A", 300),
    ("Machine B", 450),
    ("Machine C", 500)
]

df = spark.createDataFrame(
    data,
    ["Machine", "Rotational Speed"]
)

df.show()

spark.stop()
