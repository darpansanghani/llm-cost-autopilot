from fastapi import APIRouter, HTTPException
from pathlib import Path
import yaml

router = APIRouter()
CONFIG_PATH = Path("config/routing.yaml")


@router.get("/models")
def list_models():
    """List all registered models with their costs and quality tiers."""
    from core.models import MODEL_REGISTRY
    return {
        key: {
            "provider": m.provider,
            "model_id": m.model_id,
            "cost_per_1k_input": m.cost_per_input_token * 1000,
            "cost_per_1k_output": m.cost_per_output_token * 1000,
            "quality_tier": m.quality_tier,
            "avg_latency_ms": m.avg_latency_ms,
        }
        for key, m in MODEL_REGISTRY.items()
    }


@router.put("/routing-config")
def update_routing_config(new_config: dict):
    """Update tier-to-model mappings without redeploying."""
    required_keys = {"tier_1", "tier_2", "tier_3"}
    if not required_keys.issubset(new_config.keys()):
        raise HTTPException(400, detail=f"Config must contain keys: {required_keys}")
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(new_config, f, default_flow_style=False)
    return {"status": "updated", "config": new_config}
