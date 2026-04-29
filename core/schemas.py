from pydantic import BaseModel, Field
from datetime import datetime, timezone
from typing import Optional


class CompletionRequest(BaseModel):
    prompt: str
    # Caller can optionally hint at use case, but the router decides the model
    use_case: Optional[str] = None
    max_tokens: int = 1024
    temperature: float = 0.7


class ProviderResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost_usd: float
    model_id: str
    provider: str


class RouterResponse(BaseModel):
    text: str
    model_key: str
    model_id: str
    complexity_tier: int
    cost_usd: float
    latency_ms: int
    input_tokens: int
    output_tokens: int
    was_escalated: bool = False
    request_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
