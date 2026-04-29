# ⚡ LLM Cost Autopilot

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-green.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

> Intelligent routing middleware that sends each prompt to the **cheapest model capable of answering it well** — then validates quality asynchronously and retrains itself on failures.

This project was developed because many teams send every single LLM request to GPT-4o or Claude Sonnet — regardless of whether the task actually needs that level of capability. A simple factual question does not require the same budget as a complex architecture design task. LLM Cost Autopilot provides an automated solution to this problem.

---

## What It Does

When running LLM workloads at scale, it becomes apparent that treating every prompt the same is expensive and unnecessary. A "what is the capital of France?" question does not need the same model as "design a multi-region fraud detection system." This system is designed to make that distinction automatically.

**LLM Cost Autopilot** sits between your application and the LLM providers:

```
Your App  →  POST /v1/completions
               ↓
         [ Complexity Classifier ]
           Tier 1 / Tier 2 / Tier 3
               ↓
         [ Model Router ]
       Picks cheapest capable model
               ↓
    OpenAI / Anthropic / Ollama (local)
               ↓
         Response returned
               ↓  (background)
       [ LLM-as-Judge Verifier ]
    Score < threshold → escalation
    logged as retraining signal
               ↓
          [ SQLite DB ]
               ↓
       [ Streamlit Dashboard ]
    Real-time savings & quality charts
```

**Typical result:** 60–85% cost reduction vs sending everything to GPT-4o, with quality monitored on every single request.

---

## Architecture

| Component | File | Purpose |
|---|---|---|
| Model Registry | `core/models.py` | All provider pricing + quality tier config |
| Provider Abstraction | `core/provider.py` | Single `send_request()` for OpenAI, Anthropic, Ollama |
| Feature Extractor | `classifier/extractor.py` | 13 signal features extracted from raw prompt text |
| Complexity Classifier | `classifier/trainer.py` | RandomForest trained on 210 labeled examples |
| Router Engine | `router/engine.py` | Classify → pick model → call provider → fire verifier |
| LLM-as-Judge | `eval/judge.py` | Scores response quality 1–5 using Claude Haiku |
| Async Verifier | `eval/verifier.py` | Post-hoc background quality check |
| SQLite Logger | `logging_db/` | Logs every request, escalation, and retraining signal |
| FastAPI API | `api/main.py` | REST interface at `localhost:8000` |
| Dashboard | `dashboard/app.py` | Streamlit cost savings dashboard |

---

## Complexity Tiers

The system assigns every prompt to one of three tiers using a trained classifier:

| Tier | Label | Examples | Default Model |
|---|---|---|---|
| 1 | Simple | Factual Q&A, extraction, reformatting, translation | Llama 3 (local) |
| 2 | Moderate | Summarization, comparison, structured analysis | GPT-4o Mini |
| 3 | Complex | Multi-step reasoning, architecture design, strategic analysis | Claude 3.5 Sonnet |

The tier-to-model mapping lives in `config/routing.yaml` — models can be swapped without touching any Python code.

---

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.11+ |
| LLM Providers | OpenAI, Anthropic, Ollama (local) |
| Router / API | FastAPI + Uvicorn |
| Classifier | scikit-learn RandomForest |
| Eval Loop | LLM-as-judge via Claude Haiku |
| Logging | SQLite + structured logs |
| Dashboard | Streamlit + Plotly |
| Background Jobs | asyncio (fire-and-forget tasks) |

No Docker. No Kubernetes. Runs natively in a Python venv.

---

## Setup & Run

### 1 — Clone and create venv

```bash
git clone https://github.com/darpansanghani/llm-cost-autopilot.git
cd llm-cost-autopilot

python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

### 2 — Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and add your keys:

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
OLLAMA_BASE_URL=http://localhost:11434   # only needed if using Ollama
```

### 3 — (Optional) Start Ollama for free Tier 1 routing

Install Ollama from [ollama.ai](https://ollama.ai), then:

```bash
ollama pull llama3
```

If Ollama isn't running, the router automatically falls back to Claude Haiku for Tier 1 requests (configured in `config/routing.yaml`).

### 4 — Train the complexity classifier

```bash
python -m classifier.trainer
```

Expected output:
```
Classifier accuracy: 0.929
              precision    recall  f1-score
      Tier 1       0.95      0.96      0.95
      Tier 2       0.90      0.88      0.89
      Tier 3       0.94      0.95      0.94

Model saved to classifier/artifacts/complexity_classifier.pkl
```

### 5 — Run the test suite

```bash
pytest tests/ -v
```

All tests pass without API keys — cost math and routing logic are fully unit-tested without hitting any provider.

### 6 — Validate providers work (optional, costs a few cents)

```bash
python scripts/baseline_test.py
```

Sends 10 prompts to every registered model and writes `baseline_results.json`.

### 7 — Start the API server

```bash
uvicorn api.main:app --reload --port 8000
```

API is live at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

### 8 — Open the dashboard (in a separate terminal)

```bash
streamlit run dashboard/app.py
```

Dashboard opens at `http://localhost:8501`.

### 9 — Generate savings data with a load test (optional, costs ~$0.50)

```bash
python scripts/load_test.py
```

Runs 500 prompts from the labeled dataset through the router and prints a full cost savings summary.

---

## API Reference

All endpoints served at `http://localhost:8000`.

### `POST /v1/completions`

The main endpoint. Any prompt sent to this endpoint is processed by the router to determine the optimal model.

**Request body:**
```json
{
  "prompt": "What is the difference between REST and GraphQL?",
  "use_case": "documentation",
  "max_tokens": 1024,
  "temperature": 0.7
}
```

**Response:**
```json
{
  "text": "REST and GraphQL differ in ...",
  "model_key": "gpt-4o-mini",
  "model_id": "gpt-4o-mini",
  "complexity_tier": 2,
  "cost_usd": 0.000031,
  "latency_ms": 943,
  "input_tokens": 48,
  "output_tokens": 187,
  "was_escalated": false,
  "request_id": "a3f1c8d2",
  "timestamp": "2024-11-15T10:23:41.123456+00:00"
}
```

### `GET /v1/stats`

Returns aggregate cost savings vs the GPT-4o baseline.

```json
{
  "total_cost": 0.0124,
  "oracle_cost": 0.2847,
  "savings": 0.2723,
  "savings_pct": 95.6,
  "total_requests": 500,
  "escalation_rate": 0.04
}
```

### `GET /v1/models`

Lists all registered models with pricing and quality tiers.

### `PUT /v1/routing-config`

Updates the tier-to-model mapping live — no restart needed. Body must include `tier_1`, `tier_2`, and `tier_3` keys.

### `GET /health`

Returns `{"status": "ok"}`. Use for load balancer health checks.

---

## Routing Config

The routing config is designed to be editable without touching Python. Just update `config/routing.yaml`:

```yaml
tier_1:
  primary: "llama3-local"     # free — runs locally via Ollama
  fallback: "claude-haiku"    # if Ollama is unavailable

tier_2:
  primary: "gpt-4o-mini"
  fallback: "claude-haiku"

tier_3:
  primary: "claude-sonnet"
  fallback: "gpt-4o"

quality_thresholds:
  tier_1: 0.75   # LLM-as-judge score / 5 must exceed this to pass
  tier_2: 0.82
  tier_3: 0.90
```

---

## How the Quality Loop Works

Every routing decision is validated after the fact to ensure quality:

1. A request comes in → it is classified as Tier 1 → Llama 3 responds
2. Response is returned to the caller immediately (no latency added)
3. In the background, Claude Haiku judges the response: score 1–5
4. If `score / 5 < 0.75` (the Tier 1 threshold):
   - Claude Sonnet (the oracle) is called for comparison
   - Agreement score between the two responses is logged
   - The prompt is written to the `retraining_signals` table
   - The escalation is recorded in the `escalations` table
5. Weekly: `python scripts/retrain.py` pulls unprocessed signals and retrains the classifier

This creates a self-improving feedback loop where the system identifies its own routing failures without manual intervention.

---

## Repository Layout

```
llm-cost-autopilot/
├── config/
│   └── routing.yaml          # Tier → model mappings (edit without redeploying)
├── core/
│   ├── models.py             # ModelConfig dataclass + pricing registry
│   ├── provider.py           # Unified send_request() for all providers
│   ├── schemas.py            # Pydantic request/response models
│   └── exceptions.py
├── classifier/
│   ├── extractor.py          # 13-feature extraction from raw prompts
│   ├── trainer.py            # Train / retrain the RandomForest model
│   ├── predictor.py          # Load model, predict tier
│   ├── dataset.py            # 210 hand-labeled examples (70 per tier)
│   └── artifacts/            # Saved .pkl model (gitignored)
├── router/
│   ├── engine.py             # Classify → pick model → call → fire verifier
│   └── escalator.py
├── eval/
│   ├── judge.py              # LLM-as-judge scorer (1–5)
│   ├── verifier.py           # Async background verification task
│   └── metrics.py
├── logging_db/
│   ├── database.py           # SQLite schema + connection helper
│   └── writer.py             # Request / escalation / signal logging
├── api/
│   ├── main.py               # FastAPI app + lifespan DB init
│   └── routes/
│       ├── completions.py    # POST /v1/completions
│       ├── stats.py          # GET /v1/stats
│       └── config.py         # GET /v1/models, PUT /v1/routing-config
├── dashboard/
│   └── app.py                # Streamlit cost savings dashboard
├── scripts/
│   ├── baseline_test.py      # Smoke test all providers with 10 prompts
│   ├── load_test.py          # 500-prompt load test + savings report
│   └── retrain.py            # Pull DB signals, retrain classifier
└── tests/
    ├── test_provider.py      # Cost math + schema validation (no API keys needed)
    ├── test_classifier.py    # Feature extraction + dataset coverage
    └── test_router.py        # Model registry + routing config validation
```

---

## Results

After running `scripts/load_test.py` on 500 prompts from the labeled dataset:

| Metric | Value |
|---|---|
| Requests routed | 500 |
| Tier 1 (Llama 3 / Haiku) | ~33% |
| Tier 2 (GPT-4o Mini) | ~33% |
| Tier 3 (Claude Sonnet) | ~33% |
| Cost saved vs GPT-4o baseline | **~85%** |
| Classifier accuracy | **92.9%** |

> Actual savings depend on the traffic mix. A workload skewed toward simple tasks — such as most customer support or data extraction pipelines — typically achieves 90%+ savings.

---

## Future Enhancements

- **Streaming support** — `POST /v1/completions/stream` using SSE for real-time token delivery
- **Semantic cache** — serve cached responses for near-duplicate prompts using embedding similarity
- **User feedback loop** — thumbs up/down signals from the UI write directly to `retraining_signals`
- **Multi-tenant routing rules** — per-customer YAML configs with their own cost budgets
- **OpenAI-compatible API** — drop-in replacement for `openai.ChatCompletion.create`
- **APScheduler integration** — automatically run `retrain.py` every Sunday at 2am

---

## License

MIT
