
import os
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql import Row

# Lokasi folder model
MODEL_PATH = "predictive_maintenance_spark_model"

# Periksa apakah folder model tersedia
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Folder model tidak ditemukan: {MODEL_PATH}"
    )

# Membuat SparkSession
spark = (
    SparkSession.builder
    .appName("TestPredictiveMaintenanceModel")
    .master("local[*]")
    .getOrCreate()
)

try:
    # Memuat model hasil training Google Colab
    model = PipelineModel.load(MODEL_PATH)

    print("Model berhasil dimuat!")
    print("Tipe model:", type(model).__name__)
    print("Versi Spark:", spark.version)

    data = [
        Row(
            Type="M",
            **{
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 100
            }
        )
    ]

    df = spark.createDataFrame(data)

    hasil = model.transform(df)

    hasil.select(
        "prediction",
        "probability"
    ).show(truncate=False)

finally:
    spark.stop()
