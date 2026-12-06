# LangSmith Quickstart - 3 Simple Steps

## Step 1: Enable in .env (Already Done ✓)

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=synthetic-data-intelligence
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

---

## Step 2: Add Global Initialization (app/main.py)

Add this at the top of the file, after imports:

```python
import os
from app.config import settings

# Enable LangSmith tracing globally
if settings.LANGCHAIN_TRACING_V2 and settings.LANGCHAIN_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
    os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
```

**Insert after line 17 (after imports, before `@asynccontextmanager`).**

---

## Step 3: Add LLM Call Tracing (app/agents/base.py)

Replace the `ainvoke_structured` method with this version:

```python
async def ainvoke_structured(
    self,
    system_prompt: str,
    user_prompt: str,
    schema: type,
    fallback: Any,
    state: Any = None,
) -> Any:
    """Invoke the LLM with structured output and LangSmith tracing."""
    if self.llm is None:
        self.record_log(state, "LLM not configured; using deterministic fallback.")
        return fallback

    import asyncio
    import time
    from langchain.callbacks import tracing_v2_enabled

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    candidates = [(settings.GEMINI_MODEL, self.llm)]
    if self.fallback_llm is not None:
        candidates.append(("gemini-2.5-flash", self.fallback_llm))

    last_err = ""
    for model_name, client in candidates:
        try:
            start_time = time.time()

            # Wrap in LangSmith trace
            with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
                cb.metadata = {
                    "agent_name": self.name,
                    "schema": schema.__name__,
                    "session_id": state.session_id if state else "unknown",
                    "model": model_name,
                }
                cb.tags = [self.name, "structured_output", schema.__name__]

                structured_llm = client.with_structured_output(schema)
                result = await asyncio.wait_for(structured_llm.ainvoke(messages), timeout=12.0)

                # Log latency
                latency_ms = (time.time() - start_time) * 1000
                self.record_log(state, f"LLM ({model_name}) succeeded for {schema.__name__} in {latency_ms:.2f}ms")
                return result

        except Exception as exc:  # noqa: BLE001
            last_err = str(exc).splitlines()[0][:180] if str(exc) else type(exc).__name__
            self.record_log(state, f"LLM ({model_name}) error ({last_err}); trying next option.")

    self.record_log(state, f"All LLM attempts failed ({last_err}); using deterministic fallback.")
    return fallback
```

**Replace lines 53-87 in `backend/app/agents/base.py`.**

---

## That's It!

Now run a test:

```bash
cd backend
.venv/Scripts/python.exe ../test_hotel_booking.py
```

Check your LangSmith dashboard: https://smith.langchain.com

You should see:
- Traces for each LLM call
- Latency metrics (in milliseconds)
- Agent names and schemas
- Session IDs for debugging

---

## Optional: Add Node-Level Tracing

For more detailed tracking, add this to `app/graph/nodes.py`:

```python
import time
from langchain.callbacks import tracing_v2_enabled
from app.config import settings

async def node_data_analyst(state: GraphState) -> GraphState:
    """Data Analyst node with LangSmith tracing."""
    start_time = time.time()

    with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
        cb.metadata = {
            "node": "data_analyst",
            "session_id": state.session_id,
            "dataset_path": state.dataset_path,
        }
        cb.tags = ["node", "data_analyst"]

        result = await analyst_agent.run(state)

        latency_ms = (time.time() - start_time) * 1000
        cb.metadata["latency_ms"] = latency_ms
        result.execution_logs.append(f"[Node Latency] data_analyst: {latency_ms:.2f}ms")

        return result
```

Apply similar pattern to other nodes: `node_requirement`, `node_planner`, `node_generator`, `node_evaluation`, `node_report`.
