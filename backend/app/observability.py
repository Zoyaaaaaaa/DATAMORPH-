"""Custom observability utilities for LangSmith integration."""

import time
from typing import Optional, Dict, Any, Callable
from langchain_core.tracers.context import tracing_v2_enabled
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
        # tracing_v2_enabled is a context manager itself
        self.tracer = tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT)
        self.tracer.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        latency_ms = (time.time() - self.start_time) * 1000
        # LangSmith automatically captures metadata via the tracer
        self.tracer.__exit__(exc_type, exc_val, exc_tb)
        return False


def trace_node_call(node_name: str):
    """Decorator for tracing node calls."""
    def decorator(func: Callable):
        async def wrapper(state, *args, **kwargs):
            start_time = time.time()

            # Simple latency tracking without LangSmith for nodes
            result = await func(state, *args, **kwargs)

            # Add latency to execution logs
            latency_ms = (time.time() - start_time) * 1000
            if hasattr(result, 'execution_logs'):
                result.execution_logs.append(f"[Node Latency] {node_name}: {latency_ms:.2f}ms")

            return result
        return wrapper
    return decorator
