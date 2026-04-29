"""
The heart of the system. Takes a prompt, classifies its complexity,
picks the right model, calls the provider, and kicks off async verification.
"""
import uuid
import asyncio
from pathlib import Path

import yaml

from core.models import MODEL_REGISTRY
from core.provider import send_request
from core.schemas import CompletionRequest, RouterResponse
from classifier.predictor import predict_tier
from logging_db.writer import log_request


def _load_routing_config() -> dict:
    config_path = Path("config/routing.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)


def _pick_model_key(tier: int, config: dict) -> str:
    tier_map = {1: "tier_1", 2: "tier_2", 3: "tier_3"}
    tier_config = config[tier_map[tier]]
    primary = tier_config["primary"]
    fallback = tier_config["fallback"]

    # Try primary model, fall back if it's not available (e.g., Ollama not running)
    if primary in MODEL_REGISTRY:
        return primary
    return fallback


def route_request(req: CompletionRequest) -> RouterResponse:
    request_id = str(uuid.uuid4())[:8]
    config = _load_routing_config()

    tier = predict_tier(req.prompt)
    model_key = _pick_model_key(tier, config)
    model_config = MODEL_REGISTRY[model_key]

    response = send_request(req.prompt, model_config, req.max_tokens, req.temperature)

    log_request(
        request_id=request_id,
        prompt=req.prompt,
        tier=tier,
        routed_model_key=model_key,
        routed_model_id=response.model_id,
        provider=response.provider,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        cost_usd=response.cost_usd,
        latency_ms=response.latency_ms,
    )

    # Kick off async verification in background (fire-and-forget)
    quality_thresholds = config.get("quality_thresholds", {})
    threshold = quality_thresholds.get(f"tier_{tier}", 0.80)

    try:
        from eval.verifier import verify_response_async
        loop = asyncio.get_running_loop()
        loop.create_task(
            verify_response_async(
                request_id=request_id,
                prompt=req.prompt,
                routed_response_text=response.text,
                routed_model_key=model_key,
                complexity_tier=tier,
                quality_threshold=threshold,
            )
        )
    except RuntimeError:
        pass  # no running loop (e.g. during tests) — verification is non-blocking

    return RouterResponse(
        text=response.text,
        model_key=model_key,
        model_id=response.model_id,
        complexity_tier=tier,
        cost_usd=response.cost_usd,
        latency_ms=response.latency_ms,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        request_id=request_id,
    )
