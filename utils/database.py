"""SQLite storage for patient predictions."""
import json
import sqlite3
from contextlib import contextmanager

import pandas as pd

DB_NAME = "neurovision.db"

DATE_FORMAT = "%d-%m-%Y %H:%M"


@contextmanager
def _connect():
    conn = sqlite3.connect(DB_NAME)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def create_database():
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT,
                patient_name TEXT,
                age INTEGER,
                gender TEXT,
                prediction TEXT,
                confidence REAL,
                scan_date TEXT
            )
            """
        )
        # Upgrade older databases in place (keeps existing records).
        existing = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
        new_columns = {
            "probabilities": "TEXT",
            "model_version": "TEXT",
            "created_by": "TEXT",
        }
        for column, ddl in new_columns.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {column} {ddl}")


def save_prediction(
    patient_id,
    patient_name,
    age,
    gender,
    prediction,
    confidence,
    scan_date,
    probabilities=None,
    model_version="vit_small_patch16_224",
    created_by=None,
):
    """Insert one record and return its row id."""
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions(
                patient_id, patient_name, age, gender, prediction,
                confidence, scan_date, probabilities, model_version, created_by
            ) VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (
                patient_id,
                patient_name,
                age,
                gender,
                prediction,
                float(confidence),
                scan_date,
                json.dumps(probabilities) if probabilities is not None else None,
                model_version,
                created_by,
            ),
        )
        return cursor.lastrowid


def get_predictions():
    """All records, newest first, as a DataFrame (includes the row id)."""
    with _connect() as conn:
        df = pd.read_sql_query(
            """
            SELECT id, patient_id, patient_name, age, gender, prediction,
                   confidence, scan_date, probabilities, model_version, created_by
            FROM predictions
            ORDER BY id DESC
            """,
            conn,
        )
    df["scan_dt"] = pd.to_datetime(df["scan_date"], format=DATE_FORMAT, errors="coerce")
    return df


def delete_prediction(record_id):
    """Delete a single record by its row id."""
    with _connect() as conn:
        conn.execute("DELETE FROM predictions WHERE id = ?", (int(record_id),))
