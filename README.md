
# Predictive Maintenance pada Manufaktur

Sistem prediksi kegagalan mesin menggunakan Random Forest
dengan Apache Spark MLlib dan Streamlit.

## Teknologi

- Python
- Apache Spark / PySpark 4.0.5
- Spark MLlib
- Random Forest
- Streamlit
- SQLite
- Dataset AI4I 2020

## Fitur

1. Dashboard Overview
2. Machine Monitoring
3. Machine Prediction
4. Prediction History
5. Penyimpanan riwayat prediksi menggunakan SQLite

## Struktur Project

```text
predictive-maintenance/
├── app.py
├── database.py
├── requirements.txt
├── model_config.json
├── model_evaluation.csv
├── ai4i2020.csv
└── predictive_maintenance_spark_model/
```

## Persyaratan

- Python
- Java JDK 17
- Hadoop Windows native binaries
- Git

## Instalasi

Clone repository:

```bash
git clone https://github.com/fadeljoanpratama/Predictive-Maintenance-pada-Manufaktur-IoT-.git
cd predictive-maintenance-iot
```

Buat virtual environment:

```bash
python -m venv kapita_selekta
```

Aktifkan virtual environment di Windows:

```powershell
.\kapita_selekta\Scripts\Activate
```

Instal dependensi:

```bash
pip install -r requirements.txt
```

Konfigurasikan JAVA_HOME dan HADOOP_HOME
sesuai lokasi instalasi pada komputer masing-masing.

## Menjalankan Aplikasi

```bash
streamlit run app.py
```

## Model

Model menggunakan Random Forest dengan Spark MLlib.
Model disimpan dalam format Spark PipelineModel
dan dimuat menggunakan PipelineModel.load().

## Database

Riwayat prediksi disimpan menggunakan SQLite
pada file prediction_history.db yang dibuat otomatis.

## Dataset

AI4I 2020 Predictive Maintenance Dataset.
