"""
Send the same 10 prompts to every registered model and log the results.
Run with: python scripts/baseline_test.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import MODEL_REGISTRY
from core.provider import send_request

TEST_PROMPTS = [
    "What is the capital of France?",
    "Extract all email addresses from: 'contact us at hello@example.com or support@company.io'",
    "Summarize the key causes of World War I in 3 sentences.",
    "Write a Python function that checks if a number is prime.",
    "Translate 'Good morning, how are you?' into Spanish, French, and German.",
    "What are the pros and cons of microservices architecture?",
    "Explain the difference between supervised and unsupervised learning.",
    "Given a list [3, 1, 4, 1, 5, 9, 2, 6], sort it without using built-in sort functions.",
    "Write a cold outreach email to a CTO about an AI cost-reduction product.",
    "Analyze the ethical implications of using AI in hiring decisions.",
]

results = []

for model_key, model_config in MODEL_REGISTRY.items():
    print(f"\n=== Testing {model_config.display_name} ===")
    for i, prompt in enumerate(TEST_PROMPTS):
        try:
            resp = send_request(prompt, model_config, max_tokens=256)
            result = {
                "model_key": model_key,
                "prompt_idx": i,
                "prompt_snippet": prompt[:60],
                "output_snippet": resp.text[:120],
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "cost_usd": resp.cost_usd,
                "latency_ms": resp.latency_ms,
            }
            results.append(result)
            print(f"  [{i}] ✓ {resp.latency_ms}ms | ${resp.cost_usd:.6f}")
        except Exception as e:
            print(f"  [{i}] ✗ {model_key} failed: {e}")

output_path = Path("baseline_results.json")
output_path.write_text(json.dumps(results, indent=2))
print(f"\nBaseline results written to {output_path}")
