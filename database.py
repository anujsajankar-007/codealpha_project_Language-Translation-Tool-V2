
import sqlite3
from datetime import datetime
from pathlib import Path

# Always use the database file beside this Python file
BASE_DIR = Path(__file__).resolve().parent
DB_NAME = BASE_DIR / "linguaai.db"


def get_connection():
    return sqlite3.connect(str(DB_NAME))


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS translations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_language TEXT NOT NULL,
                target_language TEXT NOT NULL,
                original_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def save_translation(source, target, original, translated):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO translations (
                source_language,
                target_language,
                original_text,
                translated_text,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            source,
            target,
            original,
            translated,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))


def get_history():
    with get_connection() as conn:
        return conn.execute("""
            SELECT * FROM translations
            ORDER BY id DESC
        """).fetchall()


def clear_history():
    with get_connection() as conn:
        conn.execute("DELETE FROM translations")

