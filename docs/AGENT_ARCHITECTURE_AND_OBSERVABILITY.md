# Agent Architecture & Observability

## Current Architecture Overview

```
User Request (API)
    ↓
FastAPI (generation.py)
    ↓
LangGraph Workflow (workflow.py)
    ↓
    ├─→ input_resolver (node)
    ├─→ capability_check (node) - Multi-table detection
    ├─→ data_analyst (node) → analyst_agent
    ├─→ requirement (node) → requirement_agent
    ├─→ planner (node) → planner_agent
    ├─→ generator (node) → generation_agent
    ├─→ evaluation (node) → evaluation_agent
    ├─→ privacy (node) - PII detection & safety audit (always runs)
    ├─→ report (node) → reporter_agent
    └─→ finalize_with_warnings (node) - For failed/low-quality generations
```

**Note:** Privacy evaluation always runs after evaluation, regardless of quality score, as a safety audit to detect PII even in low-quality synthetic data.

---

## Where Latency Occurs

| Level | Component | Current Tracking | LangSmith Integration |
|-------|-----------|------------------|----------------------|
| **API** | FastAPI endpoint | None | Request/response time |
| **Workflow** | LangGraph graph | None | Total workflow execution |
| **Node** | Each node (12 total) | None | Per-node latency |
| **Agent** | Each agent (6 total) | Basic logs | LLM call latency |
| **LLM** | Gemini API calls | Timeout (12s) | Token count, API latency |
| **Tool** | MCP/SDV tools | None | Tool execution time |
| **Generation** | SDV synthesizers | None | Data generation time |

---

## Detailed Component Breakdown

### 1. API Layer (`app/api/generation.py`)

**Current:**
```python
@router.post("/start")
async def start_generation(payload: GenerationStartRequest):
    # No latency tracking
    graph = build_graph_in_memory()
    final_state = await graph.astream(...)
    return GenerationStartResponse(...)
```

**With Observability:**
```python
@router.post("/start")
async def start_generation(payload: GenerationStartRequest):
    import time
    start = time.time()

    with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
        cb.metadata = {
            "session_id": payload.session_id,
            "dataset_id": payload.dataset_id,
            "user_request_length": len(payload.user_request),
        }
        cb.tags = ["api", "generation_start"]

        graph = build_graph_in_memory()
        final_state = await graph.astream(...)

        cb.metadata["api_latency_ms"] = (time.time() - start) * 1000
        return GenerationStartResponse(...)
```

**What you'll see in LangSmith:**
- API request/response time
- Session metadata
- Error tracking if request fails

---

### 2. Workflow Layer (`app/graph/workflow.py`)

**Current:**
```python
def build_graph_in_memory():
    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    return graph
```

**With Observability:**
```python
def build_graph_in_memory():
    with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
        cb.metadata = {
            "graph_type": "in_memory",
            "nodes": ["input_resolver", "data_analyst", ...],
        }
        cb.tags = ["graph", "synthetic_data_generation"]

        graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
        return graph
```

**What you'll see in LangSmith:**
- Graph structure
- Node execution order
- Total workflow time

---

### 3. Node Layer (`app/graph/nodes.py`)

**Current:**
```python
async def node_data_analyst(state: GraphState) -> GraphState:
    return await analyst_agent.run(state)
```

**With Observability:**
```python
async def node_data_analyst(state: GraphState) -> GraphState:
    import time
    start = time.time()

    with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
        cb.metadata = {
            "node": "data_analyst",
            "session_id": state.session_id,
            "dataset_path": state.dataset_path,
        }
        cb.tags = ["node", "data_analyst"]

        result = await analyst_agent.run(state)

        cb.metadata["node_latency_ms"] = (time.time() - start) * 1000
        return result
```

**What you'll see in LangSmith:**
- Per-node execution time
- Which nodes are slow
- Node input/output state

---

### 4. Agent Layer (`app/agents/base.py`)

**Current:**
```python
async def ainvoke_structured(self, system_prompt, user_prompt, schema, fallback, state):
    messages = [SystemMessage(...), HumanMessage(...)]
    result = await structured_llm.ainvoke(messages)
    return result
```

**With Observability:**
```python
async def ainvoke_structured(self, system_prompt, user_prompt, schema, fallback, state):
    import time
    start = time.time()

    with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
        cb.metadata = {
            "agent_name": self.name,
            "schema": schema.__name__,
            "session_id": state.session_id,
            "model": settings.GEMINI_MODEL,
        }
        cb.tags = [self.name, "structured_output", schema.__name__]

        messages = [SystemMessage(...), HumanMessage(...)]
        result = await structured_llm.ainvoke(messages)

        cb.metadata["llm_latency_ms"] = (time.time() - start) * 1000
        return result
```

**What you'll see in LangSmith:**
- LLM call latency
- Token usage (input/output)
- Which model was used
- Fallback attempts

---

### 5. LLM Layer (Gemini API)

**Current:**
```python
ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.2,
    max_tokens=4096,
    timeout=20,
)
```

**With Observability:**
LangSmith automatically tracks:
- Token count (input/output)
- API latency
- Cost estimation
- Model version

**What you'll see in LangSmith:**
- Total tokens per call
- Cost per session
- API response time
- Rate limit errors

---

### 6. Tool Layer (MCP/SDV Tools)

**Current:**
```python
# If you have MCP tools
@tool
def profile_dataset(dataset_path: str):
    # No tracking
    return profile_data
```

**With Observability:**
```python
from langchain.callbacks import tracing_v2_enabled

@tool
def profile_dataset(dataset_path: str):
    with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
        cb.metadata = {
            "tool": "profile_dataset",
            "dataset_path": dataset_path,
        }
        cb.tags = ["tool", "mcp", "profiling"]

        result = profile_data
        return result
```

**What you'll see in LangSmith:**
- Tool execution time
- Tool inputs/outputs
- Tool errors

---

## Latency Breakdown Example

After full integration, a typical hotel booking generation might show:

```
Total Workflow: 3.2s
├─ API Layer: 50ms
├─ Workflow: 3.15s
│  ├─ input_resolver: 10ms
│  ├─ data_analyst: 150ms
│  │  └─ Schema inference: 140ms
│  ├─ requirement: 800ms
│  │  └─ LLM call (gemini-2.0-flash): 750ms
│  │     ├─ Input tokens: 245
│  │     └─ Output tokens: 89
│  ├─ planner: 400ms
│  │  └─ LLM call (gemini-2.0-flash): 380ms
│  ├─ generator: 1.5s
│  │  └─ RuleBased generation: 1.48s
│  ├─ evaluation: 200ms
│  │  └─ Validation checks: 195ms
│  └─ report: 50ms
└─ Response serialization: 10ms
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
