# Synthetic Data Intelligence Agent

Agentic platform for intelligent synthetic dataset generation, validation, and refinement.

The repository includes a local FastAPI/LangGraph prototype with deterministic generation and validation paths. PostgreSQL, Redis, S3, MCP, and LLM integrations are optional configuration points; the local API described below keeps session, dataset, and job registries in process memory.

## Architecture

| Layer | Technology |
|-------|-----------|
| Orchestration | LangGraph (StateGraph + supervisor routing + interrupts) |
| LLM | Gemini (via langchain-google-genai), deterministic fallback |
| MCP tool gateway | FastMCP + MCP Python SDK (connects to your existing SDV MCP server) |
| Generation engine | SDV (HMASynthesizer, CTGAN, TVAE, GaussianCopula) |
| Agent evaluation | DeepEval |
| Data quality | SDMetrics, Pandera, SciPy, Scikit-learn |
| Backend | FastAPI; SQLAlchemy/PostgreSQL models are not wired into the local API |
| Memory | In-memory LangGraph checkpointer/store in local mode |
| Job updates | SSE API endpoint; browser UI polls authenticated status |
| Storage | Local filesystem in local mode; S3/MinIO settings are not wired into these routes |
| Jobs | In-process background tasks; Redis settings are not wired into the local API |
| API access | Configured bearer token mapped to one local owner |

## Repository layout

```
synthetic-data-intelligence/
├── backend/              # FastAPI + LangGraph agent system
├── evals/                # DeepEval + synthetic quality tests
├── frontend/             # Clean single-page UI
├── infra/                # Docker Compose (Postgres, Redis, MinIO)
├── docs/                 # Architecture & API docs
└── sdv-mcp-server/       # Reference to your existing SDV MCP server
```

## Quick start (local, no Docker)

```bash
# 1. Create backend venv and install deps
cd backend
cp .env.example .env
# Add your GEMINI_API_KEY to .env
uv sync

# 2. Generate a long random token and put it in backend/.env as API_ACCESS_TOKEN.
#    Example token-generation command:
python -c "import secrets; print(secrets.token_urlsafe(32))"

# 3. Start the backend (from the backend directory)
uv run uvicorn app.main:app --reload --port 8000

# 4. Open http://127.0.0.1:8000 and enter the token in the UI.
```

## End-to-end flow

1. Authenticate with the locally configured bearer token; the browser retains it in memory only.
2. Create a session and upload/paste a CSV, JSON, or Excel dataset.
3. Generate one table using the deterministic local fallback or configured integrations.
4. Evaluate output constraints and run a heuristic privacy overlap check before preview/download.
5. Download only when the final report allows output.

## Evaluation

```bash
cd evals/deepeval
uv run pytest test_agents.py   # agent unit evaluations (DeepEval)
```

## Render demo deployment

The repo includes a Render Blueprint and Docker build for a single-origin demo. See [Deploy on Render](docs/DEPLOY_ON_RENDER.md) for setup, token configuration, smoke-test steps, and free-tier limitations. Use sample or disposable data only; the free service does not provide durable local file storage or persistent in-memory sessions.

## Notes

- Configure a non-empty `API_ACCESS_TOKEN` before using any API routes other than `/` and `/health`. The default owner is a single local owner, not a multi-user identity provider.
- Set `ALLOWED_ORIGINS` to the exact browser origins you use. CORS is not an authentication mechanism.
- Limits default to 1,000,000 generated rows, 25 MiB uploads/paste payloads, 1,000,000 input rows, 500 input columns, and 64 KiB prompts. Input dimensions are checked after parsing; do not treat these values as a memory-safe admission-control system for hostile traffic.
- Field-specific numeric ranges must be unambiguous. If a prompt associates ranges with multiple fields ambiguously, the requirement stage stops rather than silently applying a range incorrectly.
- Exact source-row overlap or reuse of detected source identifier values blocks the output. Generated PII-like columns can be allowed with a warning; the heuristic is not an anonymization or re-identification guarantee.
- Sessions, datasets, jobs, and graph checkpoints remain process-local and are lost on restart. Do not deploy multiple workers or expose this prototype to untrusted users or regulated data without durable storage, isolation, and operational controls.
- The browser token is held in JavaScript memory only; do not serve the UI over an untrusted network. A single shared bearer token is not suitable for public or multi-tenant deployment.
- Model-backed generation, outbound data processing, and tracing have separate privacy implications. Review the chosen provider configuration before sending confidential data to external services.
