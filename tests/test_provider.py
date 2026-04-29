"""
Tests for the provider abstraction — cost calculation and schema validation.
All tests that would hit live APIs are skipped unless env vars are set.
Run with: pytest tests/test_provider.py -v
"""
import sys
import os
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import MODEL_REGISTRY
from core.schemas import ProviderResponse, CompletionRequest, RouterResponse


class TestCostCalculation:
    """Validates pricing math without hitting any API."""

    def test_gpt4o_input_cost_is_correct(self):
        model = MODEL_REGISTRY["gpt-4o"]
        # $5 per 1M input tokens → 1M tokens should cost $5
        cost = model.cost_for(1_000_000, 0)
        assert abs(cost - 5.0) < 0.0001

    def test_gpt4o_output_cost_is_correct(self):
        model = MODEL_REGISTRY["gpt-4o"]
        # $15 per 1M output tokens → 1M tokens should cost $15
        cost = model.cost_for(0, 1_000_000)
        assert abs(cost - 15.0) < 0.0001

    def test_gpt4o_mini_is_cheaper_than_gpt4o(self):
        mini = MODEL_REGISTRY["gpt-4o-mini"]
        full = MODEL_REGISTRY["gpt-4o"]
        tokens_in, tokens_out = 500, 300
        assert mini.cost_for(tokens_in, tokens_out) < full.cost_for(tokens_in, tokens_out)

    def test_haiku_is_cheaper_than_sonnet(self):
        haiku = MODEL_REGISTRY["claude-haiku"]
        sonnet = MODEL_REGISTRY["claude-sonnet"]
        tokens_in, tokens_out = 500, 300
        assert haiku.cost_for(tokens_in, tokens_out) < sonnet.cost_for(tokens_in, tokens_out)

    def test_zero_tokens_returns_zero_cost(self):
        for model in MODEL_REGISTRY.values():
            assert model.cost_for(0, 0) == 0.0


class TestSchemas:
    """Validates Pydantic schema defaults and field types."""

    def test_completion_request_defaults(self):
        req = CompletionRequest(prompt="Hello world")
        assert req.max_tokens == 1024
        assert req.temperature == 0.7
        assert req.use_case is None

    def test_router_response_timestamp_is_set(self):
        resp = RouterResponse(
            text="hi",
            model_key="gpt-4o",
            model_id="gpt-4o",
            complexity_tier=1,
            cost_usd=0.001,
            latency_ms=100,
            input_tokens=10,
            output_tokens=5,
            request_id="abc12345",
        )
        assert resp.timestamp is not None
        assert resp.was_escalated is False

    def test_provider_response_fields(self):
        resp = ProviderResponse(
            text="Paris",
            input_tokens=10,
            output_tokens=3,
            latency_ms=250,
            cost_usd=0.00001,
            model_id="gpt-4o-mini",
            provider="openai",
        )
        assert resp.provider == "openai"
        assert resp.cost_usd > 0
