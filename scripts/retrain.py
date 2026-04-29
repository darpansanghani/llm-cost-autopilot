"""
Pull accumulated routing failures from the DB and retrain the classifier.
Schedule this weekly with cron or APScheduler.
"""
import sys
import sqlite3
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from logging_db.database import get_connection, DB_PATH
from classifier.trainer import train


def get_unused_signals() -> list[dict]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT prompt, predicted_tier FROM retraining_signals WHERE used_in_training = 0"
    ).fetchall()
    conn.close()
    return [{"prompt": r["prompt"], "tier": r["predicted_tier"]} for r in rows]


def mark_signals_used(conn):
    conn.execute("UPDATE retraining_signals SET used_in_training = 1")
    conn.commit()


if __name__ == "__main__":
    signals = get_unused_signals()
    print(f"Found {len(signals)} new routing failures to incorporate.")

    result = train(extra_examples=signals if signals else None)
    print(f"Retrained classifier — accuracy: {result['accuracy']:.3f}")

    conn = get_connection()
    mark_signals_used(conn)
    conn.close()
    print("Retraining signals marked as used.")
