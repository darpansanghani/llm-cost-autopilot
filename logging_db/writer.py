import hashlib
from datetime import datetime, timezone

from logging_db.database import get_connection


def log_request(request_id: str, prompt: str, tier: int, routed_model_key: str,
                routed_model_id: str, provider: str, input_tokens: int,
                output_tokens: int, cost_usd: float, latency_ms: int) -> None:
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    timestamp = datetime.now(timezone.utc).isoformat()

    conn = get_connection()
    conn.execute(
        """INSERT INTO requests
           (id, timestamp, prompt_hash, complexity_tier, routed_model_key, routed_model_id,
            provider, input_tokens, output_tokens, cost_usd, latency_ms)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (request_id, timestamp, prompt_hash, tier, routed_model_key, routed_model_id,
         provider, input_tokens, output_tokens, cost_usd, latency_ms)
    )
    conn.commit()
    conn.close()


def log_verification_result(result: dict) -> None:
    conn = get_connection()
    conn.execute(
        "UPDATE requests SET quality_score = ?, verification_pending = 0, was_escalated = ? WHERE id = ?",
        (result["quality_score"], int(result["escalation_triggered"]), result["request_id"])
    )

    if result.get("escalation_triggered"):
        conn.execute(
            """INSERT INTO escalations
               (request_id, timestamp, original_model_key, escalated_model_key,
                cost_delta_usd, quality_gap, oracle_agreement)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                result["request_id"],
                datetime.now(timezone.utc).isoformat(),
                result["routed_model_key"],
                "claude-sonnet",  # oracle model key
                0.0,  # calculate delta in a real escalation
                1.0 - result.get("oracle_agreement", 0.5),
                result.get("oracle_agreement"),
            )
        )

        # Write retraining signal
        conn.execute(
            """INSERT INTO retraining_signals (timestamp, prompt, predicted_tier)
               VALUES (?, ?, ?)""",
            (datetime.now(timezone.utc).isoformat(), result.get("prompt", ""), result["complexity_tier"])
        )

    conn.commit()
    conn.close()


def get_cost_summary() -> dict:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM requests").fetchall()
    conn.close()

    if not rows:
        return {
            "total_cost": 0.0,
            "oracle_cost": 0.0,
            "savings": 0.0,
            "savings_pct": 0.0,
            "total_requests": 0,
            "escalation_rate": 0.0,
        }

    from core.models import MODEL_REGISTRY

    # What would it have cost to send everything to GPT-4o?
    oracle_model = MODEL_REGISTRY["gpt-4o"]
    total_actual = sum(r["cost_usd"] for r in rows)
    total_oracle = sum(
        oracle_model.cost_for(r["input_tokens"], r["output_tokens"]) for r in rows
    )

    savings = total_oracle - total_actual
    savings_pct = (savings / total_oracle * 100) if total_oracle > 0 else 0

    return {
        "total_cost": total_actual,
        "oracle_cost": total_oracle,
        "savings": savings,
        "savings_pct": savings_pct,
        "total_requests": len(rows),
        "escalation_rate": sum(1 for r in rows if r["was_escalated"]) / len(rows),
    }
