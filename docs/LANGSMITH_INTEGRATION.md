# LangSmith Observability Integration Guide

## Overview

This guide shows where and how to integrate LangSmith observability into your synthetic data generation agent for tracking latency, performance, and debugging.

---

## 1. Global Initialization (app/main.py)

**Add LangSmith initialization at application startup.**

```python
from langchain.callbacks import tracing_v2_enabled
from app.config import settings

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Enable LangSmith tracing globally
    if settings.LANGCHAIN_TRACING_V2 and settings.LANGCHAIN_API_KEY:
        import os
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
        os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
        logger.info("LangSmith tracing enabled")
    yield
```

**Location:** `backend/app/main.py` - line 20-22

---

## 2. LLM-Level Tracing (app/agents/base.py)

**Add LangSmith callbacks to all LLM calls.**

```python
from langchain.callbacks import get_openai_callback
from langchain.tracers import LangChainTracer

class BaseAgent:
    def __init__(self, name: str, temperature: float = 0.2) -> None:
        self.name = name
        self.temperature = temperature
        self.llm = self._build_llm(settings.GEMINI_MODEL)
        # Add LangSmith tracer
        self.tracer = LangChainTracer(project_name=settings.LANGCHAIN_PROJECT)

    async def ainvoke_structured(self, system_prompt: str, user_prompt: str, schema: type, fallback: Any, state: Any = None) -> Any:
        """Invoke LLM with LangSmith tracing."""
        from langchain_core.messages import SystemMessage, HumanMessage
        from langchain.callbacks import tracing_v2_enabled

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        # Wrap in LangSmith span with custom metadata
        with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
            # Add metadata for better organization
            cb.metadata = {
                "agent_name": self.name,
                "schema": schema.__name__,
                "session_id": state.session_id if state else "unknown",
                "model": settings.GEMINI_MODEL,
            }

            # Add tags for filtering
            cb.tags = [self.name, "structured_output", schema.__name__]

            try:
                structured_llm = self.llm.with_structured_output(schema)
                result = await asyncio.wait_for(structured_llm.ainvoke(messages), timeout=12.0)

                # Log latency
                latency_ms = cb.latency if hasattr(cb, 'latency') else 0
                self.record_log(state, f"LLM call completed in {latency_ms:.2f}ms")
                return result
            except Exception as exc:
                self.record_log(state, f"LLM error: {str(exc)}")
                return fallback
```

**Location:** `backend/app/agents/base.py` - lines 53-87

---

## 3. Node-Level Tracing (app/graph/nodes.py)

**Add custom spans for each workflow node.**

```python
from langchain.tracers import LangChainTracer
from langchain.callbacks import tracing_v2_enabled
import time

async def node_data_analyst(state: GraphState) -> GraphState:
    """Data Analyst node with LangSmith tracing."""
    from app.config import settings

    start_time = time.time()

    with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
        cb.metadata = {
            "node": "data_analyst",
            "session_id": state.session_id,
            "dataset_path": state.dataset_path,
        }
        cb.tags = ["node", "data_analyst", "analysis"]

        result = await analyst_agent.run(state)

        # Record node latency
        latency_ms = (time.time() - start_time) * 1000
        cb.metadata["latency_ms"] = latency_ms
        result.execution_logs.append(f"[Node Latency] data_analyst: {latency_ms:.2f}ms")

        return result
```

**Apply to all nodes:**
- `node_requirement` - lines 27-28
- `node_planner` - lines 41-42
- `node_generator` - lines 54-55
- `node_evaluation` - lines 58-59
- `node_report` - lines 89-90

---

## 4. Workflow-Level Tracing (app/graph/workflow.py)

**Add tracing to the entire graph execution.**

```python
from langchain.callbacks import tracing_v2_enabled
import time

def build_graph_in_memory():
    """Build graph with LangSmith tracing enabled."""
    from app.config import settings

    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())

    # Wrap graph compilation with tracing
    with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
        cb.metadata = {
            "graph_type": "in_memory",
            "nodes": list(graph.nodes),
        }
        cb.tags = ["graph", "synthetic_data_generation"]

    return graph

# In generation.py (app/api/generation.py):
async def start_generation(payload: GenerationStartRequest):
    """Start generation with workflow-level tracing."""
    from langchain.callbacks import tracing_v2_enabled
    import time

    workflow_start = time.time()

    with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
        cb.metadata = {
            "session_id": payload.session_id,
            "dataset_id": payload.dataset_id,
            "target_rows": payload.target_rows,
            "user_request_preview": payload.user_request[:200],
        }
        cb.tags = ["workflow", "generation_start", payload.session_id]

        # ... existing graph execution code ...

        # Record total workflow latency
        workflow_latency = (time.time() - workflow_start) * 1000
        cb.metadata["workflow_latency_ms"] = workflow_latency

        return GenerationStartResponse(job_id=job_id, status=job["status"])
```

**Location:** `backend/app/graph/workflow.py` - lines 146-148 and `backend/app/api/generation.py` - lines 67-165

---

## 5. Custom Metrics Tracking (New File: app/observability.py)

**Create a dedicated observability module for custom metrics.**

```python
"""Custom observability utilities for LangSmith integration."""

import time
from typing import Optional, Dict, Any
from langchain.callbacks import tracing_v2_enabled
from app.config import settings


class ObservabilityContext:
    """Context manager for custom spans with metrics."""

    def __init__(self, name: str, metadata: Optional[Dict[str, Any]] = None, tags: Optional[list] = None):
        self.name = name
        self.metadata = metadata or {}
        self.tags = tags or []
        self.start_time = None

    def __enter__(self):
        self.start_time = time.time()
        self.cb = tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT).__enter__()
        self.cb.metadata = self.metadata
        self.cb.tags = self.tags
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        latency_ms = (time.time() - self.start_time) * 1000
        self.cb.metadata["latency_ms"] = latency_ms
        self.cb.metadata["success"] = exc_type is None
        if exc_type:
            self.cb.metadata["error"] = str(exc_val)
        self.cb.__exit__(exc_type, exc_val, exc_tb)


def trace_agent_call(agent_name: str, session_id: str):
    """Decorator for tracing agent calls."""
    def decorator(func):
        async def wrapper(state, *args, **kwargs):
            with ObservabilityContext(
                name=f"agent_{agent_name}",
                metadata={
                    "agent": agent_name,
                    "session_id": session_id,
                    "state_keys": list(state.model_dump().keys()),
                },
                tags=["agent", agent_name, "trace"]
            ):
                return await func(state, *args, **kwargs)
        return wrapper
    return decorator


def trace_tool_call(tool_name: str, session_id: str):
    """Decorator for tracing tool calls (MCP tools, SDV tools, etc.)."""
    def decorator(func):
        async def wrapper(*args, **kwargs):
            with ObservabilityContext(
                name=f"tool_{tool_name}",
                metadata={
                    "tool": tool_name,
                    "session_id": session_id,
                },
                tags=["tool", tool_name, "mcp"]
            ):
                return await func(*args, **kwargs)
        return wrapper
    return decorator
```

**Create file:** `backend/app/observability.py`

---

## 6. API Endpoint Tracing (app/api/generation.py)

**Add tracing to API endpoints for request/response tracking.**

```python
from app.observability import ObservabilityContext

@router.post("/start", response_model=GenerationStartResponse)
async def start_generation(payload: GenerationStartRequest):
    """Start generation with full observability."""
    with ObservabilityContext(
        name="api_generation_start",
        metadata={
            "session_id": payload.session_id,
            "dataset_id": payload.dataset_id,
            "target_rows": payload.target_rows,
            "request_length": len(payload.user_request),
        },
        tags=["api", "generation", "start"]
    ):
        # ... existing code ...
        return GenerationStartResponse(job_id=job_id, status=job["status"])


@router.get("/status/{job_id}")
async def generation_status(job_id: str):
    """Get job status with tracing."""
    with ObservabilityContext(
        name="api_generation_status",
        metadata={"job_id": job_id},
        tags=["api", "generation", "status"]
    ):
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "job_id": job_id,
            "status": job["status"],
            "current_node": job.get("current_node"),
            "interrupting": job.get("interrupting", False),
            "state": job.get("state"),
        }
```

**Location:** `backend/app/api/generation.py` - lines 67, 234

---

## 7. Tool Call Tracing (app/tools/)

**If you have MCP tools or SDV tools, add tracing.**

```python
from app.observability import trace_tool_call

@trace_tool_call("profile_dataset", session_id="dynamic")
async def profile_dataset(dataset_path: str, session_id: str):
    """Profile dataset with tracing."""
    # Tool implementation
    pass
```

**Location:** Any tool files in `backend/app/tools/`

---

## 8. LangSmith Dashboard Queries

**Once integrated, use these queries in LangSmith:**

### Query 1: Find slow LLM calls
```
Filter: latency_ms > 5000
Tags: ["structured_output"]
```

### Query 2: Debug failed generations
```
Filter: success = false
Tags: ["workflow", "generation_start"]
```

### Query 3: Analyze node performance
```
Filter: tags contains "node"
Group by: metadata.node
```

### Query 4: Track agent latency over time
```
Filter: tags contains "agent"
Time range: Last 7 days
Group by: metadata.agent
```

---

## 9. Advanced: Custom Evaluation Metrics

**Add custom evaluation metrics to LangSmith.**

```python
from langsmith import Client
from app.config import settings

langsmith_client = Client(api_key=settings.LANGCHAIN_API_KEY)

def log_evaluation_metric(run_id: str, metric_name: str, value: float):
    """Log custom evaluation metric to LangSmith."""
    langsmith_client.create_feedback(
        run_id=run_id,
        key=metric_name,
        score=value,
        comment=f"Custom metric: {metric_name}"
    )

# Use in evaluation agent:
async def node_evaluation(state: GraphState) -> GraphState:
    result = await evaluation_agent.run(state)

    # Log quality score to LangSmith
    if result.evaluation and result.evaluation.overall_score:
        # Get current run ID from LangSmith context
        run_id = get_current_run_id()  # You'll need to implement this
        log_evaluation_metric(run_id, "quality_score", result.evaluation.overall_score)

    return result
```

---

## 10. Monitoring Alerts

**Set up LangSmith alerts for production monitoring.**

### Alert 1: High Latency
```
Condition: latency_ms > 30000
Notification: Email/Slack
Message: "Generation took >30s for session {session_id}"
```

### Alert 2: High Failure Rate
```
Condition: success = false AND tags contains "generator"
Rate: > 5% in last hour
Notification: PagerDuty
```

### Alert 3: LLM Quota Exhaustion
```
Condition: error contains "RESOURCE_EXHAUSTED"
Notification: Email
Message: "Gemini API quota exhausted"
```

---

## Summary of Integration Points

| File | Integration Type | What to Add |
|------|------------------|--------------|
| `.env` | Configuration | Enable `LANGCHAIN_TRACING_V2=true` |
| `app/main.py` | Global init | LangSmith environment setup |
| `app/agents/base.py` | LLM-level | Custom spans for LLM calls |
| `app/graph/nodes.py` | Node-level | Custom spans for each node |
| `app/graph/workflow.py` | Workflow-level | Graph execution tracing |
| `app/api/generation.py` | API-level | Request/response tracing |
| `app/observability.py` | Utilities | Context managers & decorators |
| `app/tools/*.py` | Tool-level | MCP/SDV tool tracing |

---

## Benefits After Integration

1. **End-to-end latency tracking** - From API request to final report
2. **Per-agent performance** - See which agents are slow
3. **LLM cost tracking** - Token usage and API call costs
4. **Debug failed runs** - See exactly where failures occur
5. **Compare generation strategies** - RuleBased vs HMASynthesizer
6. **A/B testing** - Compare different prompts or models
7. **Production monitoring** - Alerts for anomalies

---

## Next Steps

1. Update `.env` and `config.py` (✓ Done)
2. Add global initialization in `main.py`
3. Add LLM-level tracing in `base.py`
4. Add node-level tracing in `nodes.py`
5. Create `observability.py` utilities
6. Add API-level tracing in `generation.py`
7. Test with a simple generation request
8. Check LangSmith dashboard: https://smith.langchain.com
