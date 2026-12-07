import sqlite3
from pathlib import Path
from datetime import datetime

import pandas as pd


# =========================================================
# 1. KONFIGURASI DATABASE
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "prediction_history.db"


# =========================================================
# 2. MEMBUAT TABEL DATABASE
# =========================================================

def create_table():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_time TEXT NOT NULL,
                machine_type TEXT NOT NULL,
                air_temperature REAL,
                process_temperature REAL,
                rotational_speed REAL,
                torque REAL,
                tool_wear REAL,
                probability_normal REAL,
                probability_failure REAL,
                prediction INTEGER,
                result TEXT
            )
        """)

        conn.commit()


# =========================================================
# 3. MENYIMPAN HASIL PREDIKSI
# =========================================================

def save_prediction(
    machine_type,
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear,
    probability_normal,
    probability_failure,
    prediction,
):

    result = "Failure" if int(prediction) == 1 else "Normal"

    prediction_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            INSERT INTO prediction_history (
                prediction_time,
                machine_type,
                air_temperature,
                process_temperature,
                rotational_speed,
                torque,
                tool_wear,
                probability_normal,
                probability_failure,
                prediction,
                result
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            prediction_time,
            machine_type,
            float(air_temperature),
            float(process_temperature),
            float(rotational_speed),
            float(torque),
            float(tool_wear),
            float(probability_normal),
            float(probability_failure),
            int(prediction),
            result,
        ))

        conn.commit()


# =========================================================
# 4. MENGAMBIL SELURUH RIWAYAT PREDIKSI
# =========================================================

def get_history():

    with sqlite3.connect(DB_PATH) as conn:

        df = pd.read_sql_query("""
            SELECT *
            FROM prediction_history
            ORDER BY id DESC
        """, conn)

    return df


# =========================================================
# 5. MENGAMBIL PREDIKSI TERAKHIR
# =========================================================

def get_latest_prediction():

    with sqlite3.connect(DB_PATH) as conn:

        df = pd.read_sql_query("""
            SELECT *
            FROM prediction_history
            ORDER BY id DESC
            LIMIT 1
        """, conn)

    return df


# =========================================================
# 6. MENGHAPUS SELURUH RIWAYAT
# =========================================================

def delete_history():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            DELETE FROM prediction_history
        """)

        conn.commit()