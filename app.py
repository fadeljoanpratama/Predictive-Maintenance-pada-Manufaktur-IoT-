import os
import json
from pathlib import Path

import streamlit as st
import pandas as pd

from database import (
    create_table,
    save_prediction,
    get_history,
    get_latest_prediction,
    delete_history,
)


# =========================================================
# 1. KONFIGURASI HALAMAN STREAMLIT
# =========================================================

st.set_page_config(
    page_title="Predictive Maintenance IoT",
    page_icon="⚙️",
    layout="wide",
)


# =========================================================
# 2. KONFIGURASI ENVIRONMENT WINDOWS
# =========================================================

os.environ["HADOOP_HOME"] = r"C:\hadoop\hadoop-3.4.1"

os.environ["JAVA_HOME"] = (
    r"C:\Program Files\Eclipse Adoptium\jdk-17.0.21.10002-hotspot"
)

hadoop_bin = os.path.join(
    os.environ["HADOOP_HOME"],
    "bin"
)

os.environ["PATH"] = (
    hadoop_bin + os.pathsep + os.environ["PATH"]
)


# Import PySpark setelah konfigurasi environment

from pyspark.sql import SparkSession

from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
)

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array


# =========================================================
# 3. KONFIGURASI DIREKTORI DAN MODEL
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = str(
    BASE_DIR / "predictive_maintenance_spark_model"
)

CONFIG_PATH = BASE_DIR / "model_config.json"


# Memeriksa keberadaan folder model

if not Path(MODEL_PATH).exists():

    st.error(
        f"Folder model tidak ditemukan: {MODEL_PATH}"
    )

    st.stop()


# Memeriksa keberadaan konfigurasi model

if not CONFIG_PATH.exists():

    st.error(
        f"File konfigurasi tidak ditemukan: {CONFIG_PATH}"
    )

    st.stop()


# Membaca konfigurasi model

with open(CONFIG_PATH, "r", encoding="utf-8") as file:

    model_config = json.load(file)


BEST_THRESHOLD = float(
    model_config["best_threshold"]
)


# =========================================================
# 4. INISIALISASI DATABASE
# =========================================================

create_table()


# =========================================================
# 5. MEMBUAT SPARK SESSION DAN MEMUAT MODEL
# =========================================================

@st.cache_resource
def load_spark_model():

    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("PredictiveMaintenanceIoT")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    model = PipelineModel.load(MODEL_PATH)

    return spark, model


# =========================================================
# 6. SIDEBAR NAVIGASI
# =========================================================

st.sidebar.title("⚙️ Predictive Maintenance")

st.sidebar.markdown(
    "Sistem Prediksi Kegagalan Mesin"
)

st.sidebar.divider()

menu = st.sidebar.selectbox(
    "Menu Navigasi",
    [
        "Dashboard Overview",
        "Machine Monitoring",
        "Machine Prediction",
        "Prediction History",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Random Forest | Apache Spark MLlib"
)


# =========================================================
# 7. DASHBOARD OVERVIEW
# =========================================================

if menu == "Dashboard Overview":

    st.title("📊 Dashboard Overview")

    st.markdown(
        """
        Dashboard utama untuk melihat ringkasan aktivitas
        prediksi kegagalan mesin berdasarkan hasil model
        Random Forest dengan Spark MLlib.
        """
    )

    history_df = get_history()

    if not history_df.empty:

        total_predictions = len(history_df)

        total_normal = int(
            (history_df["prediction"] == 0).sum()
        )

        total_failure = int(
            (history_df["prediction"] == 1).sum()
        )

        average_failure = (
            history_df["probability_failure"].mean() * 100
        )

        # Ringkasan metrik

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Total Prediksi",
                total_predictions
            )

        with col2:

            st.metric(
                "Prediksi Normal",
                total_normal
            )

        with col3:

            st.metric(
                "Prediksi Failure",
                total_failure
            )

        with col4:

            st.metric(
                "Rata-rata Probabilitas Failure",
                f"{average_failure:.2f}%"
            )

        st.divider()

        # Distribusi prediksi

        st.subheader("Distribusi Hasil Prediksi")

        distribution_df = pd.DataFrame({
            "Status": ["Normal", "Failure"],
            "Jumlah": [
                total_normal,
                total_failure,
            ],
        })

        st.bar_chart(
            distribution_df.set_index("Status")
        )

        st.divider()

        # Riwayat terbaru

        st.subheader("Lima Prediksi Terbaru")

        st.dataframe(
            history_df.head(5),
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "Belum terdapat data prediksi. "
            "Silakan buka menu Machine Prediction "
            "untuk melakukan prediksi pertama."
        )


# =========================================================
# 8. MACHINE MONITORING
# =========================================================

elif menu == "Machine Monitoring":

    st.title("🖥️ Machine Monitoring")

    st.markdown(
        """
        Halaman ini menampilkan hasil prediksi mesin terbaru
        yang tersimpan di database.
        """
    )

    latest_df = get_latest_prediction()

    if not latest_df.empty:

        latest = latest_df.iloc[0]

        st.subheader("Status Prediksi Mesin Terakhir")

        if int(latest["prediction"]) == 1:

            st.error(
                "⚠️ MESIN BERISIKO MENGALAMI KEGAGALAN"
            )

        else:

            st.success(
                "✅ MESIN DIPREDIKSI DALAM KONDISI NORMAL"
            )

        # Probabilitas

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Probabilitas Kegagalan",
                f"{latest['probability_failure'] * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Probabilitas Normal",
                f"{latest['probability_normal'] * 100:.2f}%"
            )

        st.progress(
            min(
                max(
                    float(latest["probability_failure"]),
                    0.0
                ),
                1.0
            ),
            text="Probabilitas kegagalan mesin"
        )

        st.divider()

        # Informasi mesin

        st.subheader("Parameter Mesin Terakhir")

        col1, col2 = st.columns(2)

        with col1:

            st.write(
                f"**Tipe Mesin:** {latest['machine_type']}"
            )

            st.write(
                f"**Air Temperature:** "
                f"{latest['air_temperature']} K"
            )

            st.write(
                f"**Process Temperature:** "
                f"{latest['process_temperature']} K"
            )

        with col2:

            st.write(
                f"**Rotational Speed:** "
                f"{latest['rotational_speed']} rpm"
            )

            st.write(
                f"**Torque:** {latest['torque']} Nm"
            )

            st.write(
                f"**Tool Wear:** {latest['tool_wear']} min"
            )

        st.caption(
            f"Waktu prediksi: {latest['prediction_time']}"
        )

        st.caption(
            "Data ini merupakan hasil prediksi terakhir "
            "yang tersimpan, bukan pembacaan sensor langsung."
        )

    else:

        st.info(
            "Belum ada data monitoring. "
            "Silakan lakukan prediksi melalui menu "
            "Machine Prediction."
        )


# =========================================================
# 9. MACHINE PREDICTION
# =========================================================

elif menu == "Machine Prediction":

    st.title("🔍 Machine Prediction")

    st.markdown(
        """
        Masukkan parameter operasional mesin untuk
        memprediksi potensi kegagalan menggunakan
        model Random Forest Spark MLlib.
        """
    )

    st.divider()

    st.subheader("Input Parameter Mesin")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            machine_type = st.selectbox(
                "Tipe Mesin",
                options=["L", "M", "H"],
                index=1,
                help="L = Low, M = Medium, H = High",
            )

            air_temperature = st.number_input(
                "Air Temperature (K)",
                min_value=0.0,
                value=300.0,
                step=0.1,
            )

            process_temperature = st.number_input(
                "Process Temperature (K)",
                min_value=0.0,
                value=310.0,
                step=0.1,
            )

        with col2:

            rotational_speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=0.0,
                value=1500.0,
                step=1.0,
            )

            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                value=40.0,
                step=0.1,
            )

            tool_wear = st.number_input(
                "Tool Wear (min)",
                min_value=0.0,
                value=100.0,
                step=1.0,
            )

        submit_prediction = st.form_submit_button(
            "🔍 Prediksi Kondisi Mesin",
            type="primary",
            use_container_width=True,
        )


    # Proses prediksi setelah tombol ditekan

    if submit_prediction:

        try:

            with st.spinner(
                "Memuat Spark dan menjalankan prediksi..."
            ):

                spark, model = load_spark_model()

                # Skema input Spark

                schema = StructType([
                    StructField(
                        "Type",
                        StringType(),
                        False
                    ),

                    StructField(
                        "Air temperature [K]",
                        DoubleType(),
                        False
                    ),

                    StructField(
                        "Process temperature [K]",
                        DoubleType(),
                        False
                    ),

                    StructField(
                        "Rotational speed [rpm]",
                        DoubleType(),
                        False
                    ),

                    StructField(
                        "Torque [Nm]",
                        DoubleType(),
                        False
                    ),

                    StructField(
                        "Tool wear [min]",
                        DoubleType(),
                        False
                    ),
                ])


                # Membentuk data input

                input_data = [(
                    machine_type,
                    float(air_temperature),
                    float(process_temperature),
                    float(rotational_speed),
                    float(torque),
                    float(tool_wear),
                )]


                input_df = spark.createDataFrame(
                    input_data,
                    schema=schema,
                )


                # Menjalankan model Spark MLlib

                prediction_df = model.transform(input_df)


                # Mengambil probabilitas

                result = (
                    prediction_df
                    .select(
                        vector_to_array(
                            "probability"
                        ).alias("probability")
                    )
                    .first()
                )


                probability_normal = float(
                    result["probability"][0]
                )

                probability_failure = float(
                    result["probability"][1]
                )


                # Menentukan hasil berdasarkan threshold

                if probability_failure >= BEST_THRESHOLD:

                    prediction = 1

                    status = (
                        "BERISIKO MENGALAMI KEGAGALAN"
                    )

                else:

                    prediction = 0

                    status = (
                        "MESIN DALAM KONDISI NORMAL"
                    )


                # Menyimpan hasil ke SQLite

                save_prediction(
                    machine_type=machine_type,
                    air_temperature=air_temperature,
                    process_temperature=process_temperature,
                    rotational_speed=rotational_speed,
                    torque=torque,
                    tool_wear=tool_wear,
                    probability_normal=probability_normal,
                    probability_failure=probability_failure,
                    prediction=prediction,
                )


            # Menampilkan hasil prediksi

            st.divider()

            st.subheader("Hasil Prediksi")

            if prediction == 1:

                st.error(
                    f"⚠️ {status}"
                )

            else:

                st.success(
                    f"✅ {status}"
                )


            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Probabilitas Kegagalan",
                    f"{probability_failure * 100:.2f}%"
                )

            with col2:

                st.metric(
                    "Probabilitas Mesin Normal",
                    f"{probability_normal * 100:.2f}%"
                )


            st.progress(
                min(
                    max(probability_failure, 0.0),
                    1.0
                ),
                text="Probabilitas kegagalan mesin"
            )


            st.info(
                f"""
                **Informasi Model**

                - Algoritma: {model_config["algorithm"]}
                - Framework: {model_config["framework"]}
                - Threshold: {BEST_THRESHOLD:.4f}
                - Hasil prediksi: {prediction}
                """
            )


            st.success(
                "Hasil prediksi berhasil disimpan ke database SQLite."
            )


            st.caption(
                "Hasil merupakan prediksi model berdasarkan "
                "parameter yang dimasukkan, bukan diagnosis "
                "kerusakan mesin secara langsung."
            )


        except Exception as e:

            st.error(
                "Terjadi kesalahan ketika menjalankan prediksi."
            )

            st.exception(e)


# =========================================================
# 10. PREDICTION HISTORY
# =========================================================

elif menu == "Prediction History":

    st.title("🕒 Prediction History")

    st.markdown(
        """
        Halaman ini menampilkan seluruh riwayat prediksi
        mesin yang telah tersimpan secara permanen
        menggunakan SQLite.
        """
    )

    history_df = get_history()

    if not history_df.empty:

        # Ringkasan riwayat

        total_predictions = len(history_df)

        total_normal = int(
            (history_df["prediction"] == 0).sum()
        )

        total_failure = int(
            (history_df["prediction"] == 1).sum()
        )


        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Prediksi",
                total_predictions
            )

        with col2:

            st.metric(
                "Prediksi Normal",
                total_normal
            )

        with col3:

            st.metric(
                "Prediksi Failure",
                total_failure
            )


        st.divider()

        # Tabel riwayat

        st.subheader("Daftar Riwayat Prediksi")

        display_df = history_df.copy()

        display_df["probability_normal"] = (
            display_df["probability_normal"] * 100
        ).round(2)

        display_df["probability_failure"] = (
            display_df["probability_failure"] * 100
        ).round(2)

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )


        # Download CSV

        st.divider()

        st.subheader("Unduh Riwayat Prediksi")

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download History CSV",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv",
        )


        # Grafik probabilitas

        st.divider()

        st.subheader(
            "📈 Grafik Probabilitas Kegagalan"
        )

        chart_df = history_df[
            ["id", "probability_failure"]
        ].copy()

        chart_df["probability_failure"] = (
            chart_df["probability_failure"] * 100
        )

        chart_df = chart_df.sort_values("id")

        chart_df = chart_df.set_index("id")

        st.line_chart(
            chart_df,
            y="probability_failure",
            x_label="Urutan Prediksi",
            y_label="Probabilitas Kegagalan (%)",
        )


        # Menghapus riwayat

        st.divider()

        st.subheader("Pengelolaan Riwayat")

        confirm_delete = st.checkbox(
            "Saya yakin ingin menghapus seluruh riwayat prediksi."
        )

        if st.button(
            "🗑️ Hapus Seluruh Riwayat",
            disabled=not confirm_delete,
        ):

            delete_history()

            st.success(
                "Seluruh riwayat prediksi berhasil dihapus."
            )

            st.rerun()


    else:

        st.info(
            "Belum ada riwayat prediksi. "
            "Silakan lakukan prediksi terlebih dahulu "
            "melalui menu Machine Prediction."
        )


# =========================================================
# 11. FOOTER
# =========================================================

st.sidebar.divider()

st.sidebar.caption(
    "Predictive Maintenance IoT"
)

st.sidebar.caption(
    "Random Forest | Apache Spark MLlib"
)

st.sidebar.caption(
    "SQLite Database"
)