"""
Tests for the routing engine — model selection logic and config loading.
Run with: pytest tests/test_router.py -v
"""
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import MODEL_REGISTRY, ModelConfig, get_model
from router.engine import _pick_model_key, _load_routing_config


class TestModelRegistry:
    def test_all_expected_models_present(self):
        expected_keys = {"gpt-4o", "gpt-4o-mini", "claude-sonnet", "claude-haiku", "llama3-local"}
        assert expected_keys.issubset(MODEL_REGISTRY.keys())

    def test_cost_for_returns_float(self):
        model = MODEL_REGISTRY["gpt-4o"]
        cost = model.cost_for(1000, 500)
        assert isinstance(cost, float)
        assert cost > 0

    def test_ollama_model_has_zero_cost(self):
        model = MODEL_REGISTRY["llama3-local"]
        assert model.cost_for(10000, 5000) == 0.0

    def test_get_model_raises_on_unknown_key(self):
        with pytest.raises(KeyError, match="Unknown model key"):
            get_model("nonexistent-model-xyz")

    def test_quality_tier_values_are_valid(self):
        valid_tiers = {"high", "medium", "low"}
        for model in MODEL_REGISTRY.values():
            assert model.quality_tier in valid_tiers


class TestRoutingConfig:
    def test_config_loads_successfully(self):
        config = _load_routing_config()
        assert "tier_1" in config
        assert "tier_2" in config
        assert "tier_3" in config

    def test_each_tier_has_primary_and_fallback(self):
        config = _load_routing_config()
        for tier_key in ["tier_1", "tier_2", "tier_3"]:
            assert "primary" in config[tier_key]
            assert "fallback" in config[tier_key]

    def test_tier_model_keys_exist_in_registry(self):
        config = _load_routing_config()
        for tier_key in ["tier_1", "tier_2", "tier_3"]:
            primary = config[tier_key]["primary"]
            fallback = config[tier_key]["fallback"]
            assert primary in MODEL_REGISTRY, f"Primary model '{primary}' not in registry"
            assert fallback in MODEL_REGISTRY, f"Fallback model '{fallback}' not in registry"

    def test_pick_model_key_returns_string(self):
        config = _load_routing_config()
        for tier in [1, 2, 3]:
            key = _pick_model_key(tier, config)
            assert isinstance(key, str)
            assert key in MODEL_REGISTRY
