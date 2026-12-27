# Agent Architecture & Observability

## Current Architecture Overview

The workflow is compiled once at FastAPI startup (`app.state.graph` via `lifespan` in `app/main.py`) and executed asynchronously in background tasks using `graph.astream(..., stream_mode="updates")` + `graph.aget_state(config)`. `POST /generation/start` returns a `job_id` immediately (`status="pending"`), while `GET /generation/status/{job_id}` and `GET /generation/stream/{job_id}` expose real-time `current_node`, `visited_nodes`, and final checkpoint state.

```
User Request (API: POST /generation/start -> returns job_id immediately)
    ↓
Background Worker (_run_graph_background, stream_mode="updates")
    ↓
LangGraph StateGraph (cached in app.state.graph)
    ├─→ input_resolver          (session & iteration bounds)
    ├─→ capability_check        (early guardrail: blocks multi-table / FK prompts -> unsupported_request)
    ├─→ data_analyst            (profiles uploaded dataset OR parses strict/inferred prompt schema)
    ├─→ requirement             (GenerationRequirement + Pydantic spec validator + paired/semantic pools)
    ├─→ planner                 (RuleBased / HMASynthesizer strategy + >100k approval interrupt)
    ├─→ generator               (chunked thread-offloaded generation, all-or-nothing chunk & cross-chunk checks, saves generation_spec.json)
    ├─→ evaluation              (row-by-row constraint, pattern, date-gap, & paired-column checks; fail-fast on deterministic errors)
    ├─→ privacy                 (PII column/pattern scan + source memorization overlap check -> privacy_evaluation)
    ├─→ report                  (compiles final_report with quality_score, evaluation, privacy_evaluation, nodes_executed, execution_logs)
    └─→ finalize_with_warnings  (fail-fast / warning report if quality checks fail)
```

**Note:** Privacy evaluation always runs after passing evaluation to audit PII fields and verify `0%` exact row leakage when source data is used. Unsupported multi-table / foreign-key prompts stop at `capability_check` before any LLM schema/requirement calls or data generation run.

---

## Implemented Observability & Execution Behavior

| Level | Component | Current Implementation |
|-------|-----------|------------------------|
| **API** | `app/api/generation.py` | Non-blocking background execution, API start latency logging, live `current_node` + `visited_nodes` in `/status/{job_id}` and SSE `/stream/{job_id}`, interrupt resume (`/approve`, `/clarify`) |
| **Workflow** | `app/graph/workflow.py` | Single startup-compiled graph cached in `app.state.graph`; `nodes_executed` persisted in `GraphState` |
| **Node** | `app/graph/nodes.py` | All nodes record wall-clock `[Node Latency]` into `execution_logs` and append their name to `nodes_executed` |
| **Agent / LLM** | `app/agents/base.py` | Primary model (`settings.GEMINI_MODEL`, default `gemini-2.5-flash`) with logged fallback; global LangSmith tracing via env vars (`LANGSMITH_TRACING` / `LANGCHAIN_TRACING_V2`, no per-call `tracing_v2_enabled` wrappers) |
| **Data Core** | `app/agents/generator.py` & `app/tools/constraints.py` | LLM writes typed specs and domain value/paired pools only (never raw rows); Python/NumPy generates 10k-row chunks in `asyncio.to_thread(...)`, validates every chunk + cross-chunk uniqueness, enforces paired/cross-column/date-gap rules, and saves `generation_spec.json` |
| **Privacy** | `node_privacy_evaluation` (`nodes.py`) | Scans synthetic outputs for PII (`name`, `email`, `phone`, `address`, `dob`, `zip`) and checks exact row overlap vs. uploaded source data |
| **Standalone Validation** | `app/api/validation.py` | `POST /validation/start` audits existing datasets directly without invoking generation or modifying source files |

---

## Detailed Component Breakdown (Implemented)

### 1. API Layer (`app/api/generation.py`)

- `POST /generation/start` initializes job state, launches `_run_graph_background(job_id)` via `asyncio.create_task(...)`, and returns `{"job_id": ..., "status": "pending"}` immediately.
- `_run_graph_background` consumes `async for chunk in graph.astream(..., config=config, stream_mode="updates")`, updating `job["current_node"]`, appending to `job["visited_nodes"]`, and signaling SSE subscribers after every node transition, then retrieves the authoritative checkpoint via `await graph.aget_state(config)`.
- `POST /generation/approve` and `POST /generation/clarify` update interrupt answers and re-dispatch `_run_graph_background` so paused runs resume cleanly.

### 2. Typed Spec & Validation Core (`app/graph/state.py`, `app/tools/constraints.py`)

- `GenerationRequirement` enforces Pydantic `@model_validator(mode="after")` checks to reject impossible specifications early (`min > max`, `date_min > date_max`, negative `target_rows`, contradictory cross-column rules).
- `extract_explicit_columns` parses strict schemas from bullets, `col: description` lists, numbered fields, and inline lists.
- `extract_field_constraints`, `extract_cross_column_rules`, and `extract_paired_dependencies` generically extract enums (both `one of` and colon-separated lists), regex patterns (`digit_length`, `alpha_length`, `email`, `id_regex`), date/numeric ranges, year-gap rules (`min_years_after`), and `A -> B` paired column dependencies.
- `validate_synthetic_dataframe` scores exact rule compliance (`passed_checks / total_checks`) alongside `paired_constraints` consistency and cross-column ordering.

### 3. Chunked Generation & Fail-Fast Routing (`app/agents/generator.py`, `evaluator.py`, `routing.py`)

- Pure-text generation runs inside `GenerationAgent._generate_chunked_with_validation` via `asyncio.to_thread` in `10,000`-row chunks (`row_offset` passed continuously so IDs remain unique across chunks).
- Validation uses an all-or-nothing policy: if any chunk or post-concatenation cross-chunk check fails, stale outputs are cleaned, no data is published, and `EvaluationAgent` + `route_after_evaluation` terminate immediately (`iterations=0`) with the exact failing rule instead of looping blindly.
- Reproducibility specs (`generation_id`, `random_seed`, columns, `field_constraints`, `cross_column_rules`, `paired_constraints`, `semantic_hints`) are saved alongside CSV/JSON artifacts in `generation_spec.json`.

### 4. Privacy Evaluation & Final Report (`app/graph/nodes.py`, `app/agents/reporter.py`)

- `node_privacy_evaluation` populates `state.evaluation.privacy_evaluation` with detected PII-like columns, source-identifier overlap, exact-row overlap, source-dataset presence, risk, and warnings.
- Exact source-row overlap or values reused from source columns heuristically detected as identifiers marks evaluation `fail`, removes generated artifacts under the configured output root, and prevents preview/download. Generated PII-like fields without source overlap remain allowed with an explicit warning; this heuristic is not an anonymity guarantee.
- `ReporterAgent` publishes top-level `decision`, `quality_score`, `privacy_evaluation`, `nodes_executed`, and `execution_logs` in `final_report`, alongside nested `generation` and `evaluation` breakdowns.

### Local API security boundary

- Session, dataset, generation, evaluation, and validation routes require `API_ACCESS_TOKEN` as a bearer token. It maps to one configured `API_OWNER_ID`; this is a single-owner local prototype, not multi-tenant identity.
- Local session, dataset, job, and checkpoint state remains in process memory. Use only on a trusted local environment; persistence, multi-worker sharing, and production-grade isolation are not provided by these fallbacks.

### 5. LLM Layer (`app/agents/base.py`, `app/config.py`)

- Default model updated to `gemini-2.5-flash` (with automatic failover and explicit logging of winning model and any quota/timeout fallback).
- Global LangSmith tracing is enabled via `LANGCHAIN_TRACING_V2` / `LANGSMITH_TRACING` environment variables in `app/main.py` rather than per-call `tracing_v2_enabled` wrappers.

---

## Latency Breakdown Example (Measured Typical Single-Table Run)

```text
API /generation/start: < 5ms (returns job_id immediately)
Background Workflow (~3s - 8s with LLM, < 100ms deterministic fallback):
  ├─ input_resolver: ~0ms
  ├─ capability_check: < 1ms
  ├─ data_analyst: ~0ms (strict prompt) / profiling ms (CSV)
  ├─ requirement: ~3s - 7s (Gemini GenerationRequirement + SemanticDomainHints/paired mappings)
  ├─ planner: ~0ms
  ├─ generator: ~10ms - 50ms (chunked NumPy/Pandas + chunk validation)
  ├─ evaluation: ~15ms - 35ms (all-rows validation + diversity metrics)
  ├─ privacy: ~1ms - 10ms (PII scan + memorization overlap check)
  └─ report: ~2ms - 5ms
```

---

## Key Metrics to Track

### 1. Performance Metrics
- **Total workflow latency** - End-to-end time
- **Per-node latency** - Identify bottlenecks
- **LLM latency** - API call performance
- **Token usage** - Cost tracking

### 2. Quality Metrics
- **Evaluation score** - Data quality (0-1)
- **Constraint violations** - Number of failed checks
- **Refinement iterations** - How many loops needed

### 3. Reliability Metrics
- **Success rate** - Pass/fail ratio
- **LLM fallback rate** - How often deterministic used
- **Error types** - Common failure modes

### 4. Business Metrics
- **Rows generated** - Throughput
- **Generation strategy** - RuleBased vs HMASynthesizer
- **Dataset type** - Single vs multi-table

---

## LangSmith Dashboard Views

### View 1: Performance Summary
```
Filter: Last 24 hours
Group by: tags
Metrics:
- Average latency
- P95 latency
- P99 latency
- Total cost
```

### View 2: Agent Comparison
```
Filter: tags contains "agent"
Group by: metadata.agent_name
Metrics:
- LLM calls per agent
- Average latency per agent
- Token usage per agent
```

### View 3: Error Analysis
```
Filter: success = false
Group by: metadata.error
Metrics:
- Error frequency
- Error latency
- Affected sessions
```

### View 4: Session Timeline
```
Filter: session_id = "sess-hotel-52560"
View: Timeline
Shows:
- Sequential node execution
- Parallel operations (if any)
- LLM calls nested within nodes
```

---

## Debugging Scenarios

### Scenario 1: Slow Generation
**Symptom:** Workflow takes >30s

**LangSmith Investigation:**
1. Open slow run in LangSmith
2. Check node-level latencies
3. Identify slowest node (likely `generator`)
4. Drill into `generator` node
5. Check if LLM or SDV is slow
6. If LLM: check token count, model choice
7. If SDV: check row count, synthesizer config

### Scenario 2: High LLM Costs
**Symptom:** Unexpected API costs

**LangSmith Investigation:**
1. Filter by "llm" tag
2. Group by model
3. Check token usage per model
4. Identify high-token prompts
5. Optimize prompts or switch models

### Scenario 3: Intermittent Failures
**Symptom:** 10% of requests fail

**LangSmith Investigation:**
1. Filter failed runs
2. Group by error type
3. Check if errors correlate with:
   - Specific sessions
   - Large datasets
   - Specific models
4. Add retries or fallbacks

---

## Production Monitoring

### Alert: High Latency
```
Condition: workflow_latency_ms > 30000
Notification: Slack webhook
Message: "Slow generation: {session_id} took {latency}ms"
```

### Alert: LLM Quota
```
Condition: error contains "RESOURCE_EXHAUSTED"
Notification: Email
Message: "Gemini quota exhausted, switching to fallback"
```

### Alert: Low Quality
```
Condition: evaluation_score < 0.7
Notification: PagerDuty
Message: "Low quality generation: {session_id} score {score}"
```

---

## Summary

| Integration Point | Effort | Value |
|-------------------|--------|-------|
| Global init (main.py) | 5 min | ✓ Essential |
| LLM tracing (base.py) | 10 min | ✓ High value |
| Node tracing (nodes.py) | 30 min | ✓ High value |
| API tracing (generation.py) | 15 min | ✓ Medium value |
| Tool tracing | 20 min | Optional |
| Custom metrics | 30 min | Optional |

**Recommended minimum:**
1. Global init (Step 2 in Quickstart)
2. LLM tracing (Step 3 in Quickstart)

This gives you:
- LLM latency tracking
- Token usage
- Cost estimation
- Error visibility

**Recommended for production:**
- Add node-level tracing
- Add API-level tracing
- Set up alerts

This gives you:
- End-to-end latency
- Bottleneck identification
- Production monitoring
