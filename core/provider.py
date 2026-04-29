import time
import os
import httpx
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

import openai
import anthropic

from core.models import ModelConfig
from core.schemas import ProviderResponse

load_dotenv()


def send_request(prompt: str, model: ModelConfig, max_tokens: int = 1024, temperature: float = 0.7) -> ProviderResponse:
    """
    Unified interface for calling any LLM provider.
    Returns a standard ProviderResponse regardless of which provider handled it.
    """
    if model.provider == "openai":
        return _call_openai(prompt, model, max_tokens, temperature)
    elif model.provider == "anthropic":
        return _call_anthropic(prompt, model, max_tokens, temperature)
    elif model.provider == "ollama":
        return _call_ollama(prompt, model, max_tokens, temperature)
    else:
        raise ValueError(f"Unsupported provider: {model.provider}")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
def _call_openai(prompt: str, model: ModelConfig, max_tokens: int, temperature: float) -> ProviderResponse:
    client = openai.OpenAI(base_url=os.getenv("OPENAI_BASE_URL") if os.getenv("OPENAI_BASE_URL") else "https://api.openai.com/v1", api_key=os.getenv("OPENAI_API_KEY"))
    start = time.monotonic()

    response = client.chat.completions.create(
        model=model.model_id,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )

    latency_ms = int((time.monotonic() - start) * 1000)
    input_tok = response.usage.prompt_tokens
    output_tok = response.usage.completion_tokens

    return ProviderResponse(
        text=response.choices[0].message.content,
        input_tokens=input_tok,
        output_tokens=output_tok,
        latency_ms=latency_ms,
        cost_usd=model.cost_for(input_tok, output_tok),
        model_id=model.model_id,
        provider=model.provider,
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
def _call_anthropic(prompt: str, model: ModelConfig, max_tokens: int, temperature: float) -> ProviderResponse:
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    start = time.monotonic()

    response = client.messages.create(
        model=model.model_id,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )

    latency_ms = int((time.monotonic() - start) * 1000)
    input_tok = response.usage.input_tokens
    output_tok = response.usage.output_tokens

    return ProviderResponse(
        text=response.content[0].text,
        input_tokens=input_tok,
        output_tokens=output_tok,
        latency_ms=latency_ms,
        cost_usd=model.cost_for(input_tok, output_tok),
        model_id=model.model_id,
        provider=model.provider,
    )


def _call_ollama(prompt: str, model: ModelConfig, max_tokens: int, temperature: float) -> ProviderResponse:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    start = time.monotonic()

    payload = {
        "model": model.model_id,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }

    resp = httpx.post(f"{base_url}/api/generate", json=payload, timeout=60.0)
    resp.raise_for_status()
    data = resp.json()

    latency_ms = int((time.monotonic() - start) * 1000)
    # Ollama counts tokens differently — use character estimate as fallback
    input_tok = data.get("prompt_eval_count", len(prompt) // 4)
    output_tok = data.get("eval_count", len(data.get("response", "")) // 4)

    return ProviderResponse(
        text=data["response"],
        input_tokens=input_tok,
        output_tokens=output_tok,
        latency_ms=latency_ms,
        cost_usd=0.0,  # local model, no API cost
        model_id=model.model_id,
        provider=model.provider,
    )
