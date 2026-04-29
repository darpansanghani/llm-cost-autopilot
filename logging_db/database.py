"""
SQLite schema for logging every request, verification result, and escalation event.
All cost savings calculations derive from this data.
"""
import sqlite3
from pathlib import Path

DB_PATH = Path("autopilot.db")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def initialize_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            prompt_hash TEXT NOT NULL,
            complexity_tier INTEGER NOT NULL,
            routed_model_key TEXT NOT NULL,
            routed_model_id TEXT NOT NULL,
            provider TEXT NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            cost_usd REAL NOT NULL,
            latency_ms INTEGER NOT NULL,
            was_escalated INTEGER DEFAULT 0,
            quality_score REAL,
            verification_pending INTEGER DEFAULT 1
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS escalations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            original_model_key TEXT NOT NULL,
            escalated_model_key TEXT NOT NULL,
            cost_delta_usd REAL NOT NULL,
            quality_gap REAL NOT NULL,
            oracle_agreement REAL,
            FOREIGN KEY (request_id) REFERENCES requests(id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS retraining_signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            prompt TEXT NOT NULL,
            predicted_tier INTEGER NOT NULL,
            corrected_tier INTEGER,
            used_in_training INTEGER DEFAULT 0
        )
    """)

    conn.commit()
    conn.close()
    print(f"Database initialized at {DB_PATH}")
