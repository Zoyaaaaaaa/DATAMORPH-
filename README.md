# Synthetic Data Intelligence Agent

Agentic platform for intelligent synthetic dataset generation, validation, and refinement.

**LangGraph is the brain. MCP is the tool integration layer. SDV is the synthetic data engine. DeepEval evaluates agent behavior. PostgreSQL persists state and memory.**

## Architecture

| Layer | Technology |
|-------|-----------|
| Orchestration | LangGraph (StateGraph + supervisor routing + interrupts) |
| LLM | Gemini (via langchain-google-genai), deterministic fallback |
| MCP tool gateway | FastMCP + MCP Python SDK (connects to your existing SDV MCP server) |
| Generation engine | SDV (HMASynthesizer, CTGAN, TVAE, GaussianCopula) |
| Agent evaluation | DeepEval |
| Data quality | SDMetrics, Pandera, SciPy, Scikit-learn |
| Backend | FastAPI + SQLAlchemy (PostgreSQL) |
| Memory | LangGraph Postgres checkpointer + PostgresStore |
| Streaming | SSE |
| Storage | S3 / MinIO |
| Jobs | Redis |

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

# 2. Run your existing SDV MCP server (separate terminal)
cd C:\Users\Os\Documents\PP\MCP\svd-mcp
uv run server.py

# 3. Start the backend
cd backend
uv run uvicorn app.main:app --reload --port 8000

# 4. Open the frontend
open frontend/index.html   # or serve with any static server
```

## End-to-end flow

1. Create a session → upload a CSV/Excel/JSON dataset
2. Chat: "Generate 50,000 more records. Increase failed transactions to 20%..."
3. Data Analyst profiles the dataset (deterministic)
4. Requirement Agent translates intent into a formal spec
5. Planner selects a generation strategy (HMASynthesizer for multi-table, etc.)
6. Generation Agent invokes your SDV MCP tools (`sdv_generate`, etc.)
7. Evaluation Agent runs SDV/SDMetrics/Pandera checks
8. Refinement loop if quality is below threshold
9. Reporting Agent produces final report + download

## Evaluation

```bash
cd evals/deepeval
uv run pytest test_agents.py   # agent unit evaluations (DeepEval)
```

## Notes

- The existing SDV MCP server at `C:\Users\Os\Documents\PP\MCP\svd-mcp` is extended with new tools (`inspect_dataset`, `profile_dataset`, `infer_metadata`, `sdv_generate_with_config`, etc.) while keeping `sdv_generate`, `sdv_evaluate`, `sdv_visualize` fully compatible.
- Without a `GEMINI_API_KEY`, all agents run in deterministic fallback mode so you can test the full workflow locally.
- PostgreSQL checkpointer/PostgresStore are used when `DATABASE_URL` is set; otherwise in-memory fallbacks are used.
