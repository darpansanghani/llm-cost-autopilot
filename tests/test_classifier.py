"""
Tests for the complexity classifier — feature extraction and tier prediction.
Run with: pytest tests/test_classifier.py -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from classifier.extractor import extract_features, features_to_vector, PromptFeatures
from classifier.dataset import get_seed_dataset


class TestFeatureExtractor:
    def test_simple_factual_prompt_has_low_tier3_signals(self):
        features = extract_features("What is the capital of France?")
        assert features.tier3_signal_count == 0
        assert features.tier1_signal_count >= 1  # "what is" matches

    def test_code_block_detected(self):
        prompt = "Review this code:\n```python\ndef foo(): pass\n```"
        features = extract_features(prompt)
        assert features.has_code_block is True

    def test_numbered_steps_detected(self):
        prompt = "1. First do this\n2. Then do that\n3. Finally this"
        features = extract_features(prompt)
        assert features.has_numbered_steps is True

    def test_complex_design_prompt_has_high_tier3_signals(self):
        prompt = "Design and architect a multi-region distributed system. Analyze and evaluate tradeoffs."
        features = extract_features(prompt)
        assert features.tier3_signal_count >= 3

    def test_features_to_vector_length_is_consistent(self):
        features = extract_features("Some prompt text.")
        vector = features_to_vector(features)
        assert len(vector) == 13  # must match the number of features

    def test_vector_contains_only_numbers(self):
        features = extract_features("Extract all emails from this text.")
        vector = features_to_vector(features)
        assert all(isinstance(v, (int, float)) for v in vector)


class TestDataset:
    def test_dataset_has_minimum_examples(self):
        dataset = get_seed_dataset()
        assert len(dataset) >= 200

    def test_all_three_tiers_represented(self):
        dataset = get_seed_dataset()
        tiers = {ex.tier for ex in dataset}
        assert tiers == {1, 2, 3}

    def test_each_tier_has_at_least_60_examples(self):
        dataset = get_seed_dataset()
        for tier in [1, 2, 3]:
            count = sum(1 for ex in dataset if ex.tier == tier)
            assert count >= 60, f"Tier {tier} has only {count} examples"

    def test_no_empty_prompts(self):
        dataset = get_seed_dataset()
        assert all(len(ex.prompt.strip()) > 0 for ex in dataset)
