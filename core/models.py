from dataclasses import dataclass
from typing import Literal


QualityTier = Literal["high", "medium", "low"]


@dataclass
class ModelConfig:
    provider: str           # "openai", "anthropic", "ollama"
    model_id: str           # exact model string passed to the API
    cost_per_input_token: float   # USD per 1 token
    cost_per_output_token: float  # USD per 1 token
    avg_latency_ms: int     # rough estimate in milliseconds
    quality_tier: QualityTier
    display_name: str = ""

    def cost_for(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.cost_per_input_token
            + output_tokens * self.cost_per_output_token
        )


# Prices sourced from official provider pricing pages — update as they change
MODEL_REGISTRY: dict[str, ModelConfig] = {
    "gpt-4o": ModelConfig(
        provider="openai",
        model_id="gpt-4o",
        cost_per_input_token=5.00 / 1_000_000,   # $5.00 / 1M tokens
        cost_per_output_token=15.00 / 1_000_000,
        avg_latency_ms=3000,
        quality_tier="high",
        display_name="GPT-4o",
    ),
    "gpt-4o-mini": ModelConfig(
        provider="openai",
        model_id="gpt-4o-mini",
        cost_per_input_token=0.15 / 1_000_000,   # $0.15 / 1M tokens
        cost_per_output_token=0.60 / 1_000_000,
        avg_latency_ms=1200,
        quality_tier="medium",
        display_name="GPT-4o Mini",
    ),
    "claude-sonnet": ModelConfig(
        provider="anthropic",
        model_id="claude-3-5-sonnet-20241022",
        cost_per_input_token=3.00 / 1_000_000,
        cost_per_output_token=15.00 / 1_000_000,
        avg_latency_ms=2500,
        quality_tier="high",
        display_name="Claude 3.5 Sonnet",
    ),
    "claude-haiku": ModelConfig(
        provider="anthropic",
        model_id="claude-3-haiku-20240307",
        cost_per_input_token=0.25 / 1_000_000,
        cost_per_output_token=1.25 / 1_000_000,
        avg_latency_ms=800,
        quality_tier="low",
        display_name="Claude Haiku",
    ),
    "llama3-local": ModelConfig(
        provider="ollama",
        model_id="llama3",
        cost_per_input_token=0.0,   # local — no API cost
        cost_per_output_token=0.0,
        avg_latency_ms=2000,
        quality_tier="low",
        display_name="Llama 3 (Local)",
    ),
}


def get_model(key: str) -> ModelConfig:
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model key '{key}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[key]
