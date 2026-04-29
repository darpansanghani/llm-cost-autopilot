"""
Send 500 diverse prompts through the system and generate a final cost savings report.
Run with: python scripts/load_test.py
"""
import sys
import json
import time
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.schemas import CompletionRequest
from router.engine import route_request
from logging_db.database import initialize_db
from logging_db.writer import get_cost_summary
from classifier.dataset import get_seed_dataset

# Bootstrap the database tables before any requests are logged
initialize_db()

# Use the labeled dataset as a diverse prompt pool
dataset = get_seed_dataset()
prompts = [ex.prompt for ex in dataset]

# Extend with slight variations to simulate real traffic patterns
extended = prompts * 3  # 210+ prompts -> ~630
random.shuffle(extended)
sample = extended[:500]

results = []
print(f"Running load test with {len(sample)} prompts...\n")

for i, prompt in enumerate(sample):
    try:
        req = CompletionRequest(prompt=prompt, max_tokens=256)
        result = route_request(req)
        results.append({
            "prompt_idx": i,
            "tier": result.complexity_tier,
            "model": result.model_key,
            "cost": result.cost_usd,
            "latency_ms": result.latency_ms,
        })
        if i % 50 == 0:
            print(f"  Progress: {i}/{len(sample)} requests...")
    except Exception as e:
        print(f"  [{i}] Failed: {e}")
    time.sleep(0.1)  # be a good API citizen

summary = get_cost_summary()
print("\n=== LOAD TEST COMPLETE ===")
print(f"Total requests:     {summary['total_requests']:,}")
print(f"Actual spend:       ${summary['total_cost']:.4f}")
print(f"GPT-4o baseline:    ${summary['oracle_cost']:.4f}")
print(f"Cost saved:         ${summary['savings']:.4f}")
print(f"Savings %:          {summary['savings_pct']:.1f}%")
print(f"Escalation rate:    {summary['escalation_rate']:.1%}")

Path("load_test_results.json").write_text(json.dumps({"summary": summary, "samples": results[:20]}, indent=2))
print("\nResults saved to load_test_results.json")
