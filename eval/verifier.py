"""
Post-hoc async verification of routing decisions.
After the response is returned to the user, this runs in the background to check quality.
If quality is below threshold, it logs a routing failure and escalates if possible.
"""
import asyncio

from core.models import MODEL_REGISTRY
from core.provider import send_request
from eval.judge import judge_response, judge_agreement
from logging_db.writer import log_verification_result


ORACLE_MODEL_KEY = "claude-sonnet"  # the model we compare cheap responses against


async def verify_response_async(
    request_id: str,
    prompt: str,
    routed_response_text: str,
    routed_model_key: str,
    complexity_tier: int,
    quality_threshold: float,
) -> dict:
    """
    Runs asynchronously after the API response is sent to the user.
    Returns a verification result dict.
    """
    loop = asyncio.get_running_loop()

    # Run the synchronous judge call in a thread pool so we don't block
    quality_score = await loop.run_in_executor(
        None, judge_response, prompt, routed_response_text
    )

    normalized_score = quality_score / 5.0  # normalize to 0–1
    passed = normalized_score >= quality_threshold

    result = {
        "request_id": request_id,
        "routed_model_key": routed_model_key,
        "complexity_tier": complexity_tier,
        "quality_score": normalized_score,
        "quality_threshold": quality_threshold,
        "passed": passed,
        "escalation_triggered": False,
        "oracle_agreement": None,
    }

    if not passed:
        # Get oracle response for comparison and retraining signal
        oracle_model = MODEL_REGISTRY[ORACLE_MODEL_KEY]
        oracle_response = await loop.run_in_executor(
            None, send_request, prompt, oracle_model, 1024, 0.7
        )

        agreement = await loop.run_in_executor(
            None, judge_agreement, routed_response_text, oracle_response.text, prompt
        )

        result["oracle_agreement"] = agreement
        result["escalation_triggered"] = True

        # Write failure as a retraining signal (the tier was misclassified)
        await loop.run_in_executor(
            None,
            log_verification_result,
            {**result, "prompt": prompt, "oracle_response": oracle_response.text},
        )

    return result
