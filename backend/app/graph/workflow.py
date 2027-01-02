"""LangGraph workflow assembly with PostgreSQL checkpointer and store."""

from __future__ import annotations

from typing import Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from app.graph.state import GraphState
from app.graph.nodes import (
    node_input_resolver,
    node_data_analyst,
    node_requirement,
    node_capability_check,
    node_clarification,
    node_planner,
    node_approval,
    node_generator,
    node_evaluation,
    node_refinement,
    node_privacy_evaluation,
    node_report,
    node_finalize_with_warnings,
    node_unsupported_request,
)
from app.graph.routing import (
    route_after_input,
    route_after_requirement,
    route_after_capability_check,
    route_after_planner,
    route_after_approval,
    route_after_generation,
    route_after_evaluation,
    route_after_refinement,
    route_after_privacy,
)

try:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from langgraph.store.postgres import PostgresStore
    _POSTGRES_AVAILABLE = True
except Exception:  # pragma: no cover - postgres optional in dev
    AsyncPostgresSaver = None  # type: ignore
    PostgresStore = None  # type: ignore
    _POSTGRES_AVAILABLE = False


def build_graph(
    checkpointer=None,
    store=None,
):
    """Build the LangGraph StateGraph.

    If checkpointer/store are not provided, in-memory fallbacks are used
    so the system runs without PostgreSQL during development.
    """
    if checkpointer is None:
        checkpointer = MemorySaver()
    if store is None:
        store = InMemoryStore()

    builder = StateGraph(GraphState)

    # Nodes
    builder.add_node("input_resolver", node_input_resolver)
    builder.add_node("data_analyst", node_data_analyst)
    builder.add_node("requirement", node_requirement)
    builder.add_node("capability_check", node_capability_check)
    builder.add_node("clarification", node_clarification)
    builder.add_node("planner", node_planner)
    builder.add_node("approval", node_approval)
    builder.add_node("generator", node_generator)
    builder.add_node("evaluation", node_evaluation)
    builder.add_node("refinement", node_refinement)
    builder.add_node("privacy", node_privacy_evaluation)
    builder.add_node("report", node_report)
    builder.add_node("finalize_with_warnings", node_finalize_with_warnings)
    builder.add_node("unsupported_request", node_unsupported_request)

    # Entry point
    builder.set_entry_point("input_resolver")

    # Edges with routing
    builder.add_conditional_edges("input_resolver", route_after_input, {
        "capability_check": "capability_check",
        "data_analyst": "data_analyst",
        "unsupported_request": "unsupported_request",
        "end": END,
    })
    builder.add_conditional_edges("capability_check", route_after_capability_check, {
        "data_analyst": "data_analyst",
        "unsupported_request": "unsupported_request",
        "end": END,
    })
    builder.add_conditional_edges("data_analyst", lambda _: "requirement", {
        "requirement": "requirement",
    })
    builder.add_conditional_edges("requirement", route_after_requirement, {
        "clarification": "clarification",
        "planner": "planner",
        "unsupported_request": "unsupported_request",
        "end": END,
    })
    # Clarification is an interrupt — waits for external input
    builder.add_conditional_edges("clarification", lambda _: "requirement", {
        "requirement": "requirement",
    })
    builder.add_conditional_edges("planner", route_after_planner, {
        "approval": "approval",
        "generator": "generator",
        "end": END,
    })
    # Approval is an interrupt — waits for external input
    builder.add_conditional_edges("approval", route_after_approval, {
        "generator": "generator",
        "planner": "planner",
        "approval_wait": END,  # interrupt: wait for user
    })
    builder.add_conditional_edges("generator", route_after_generation, {
        "evaluation": "evaluation",
    })
    builder.add_conditional_edges("evaluation", route_after_evaluation, {
        "refinement": "refinement",
        "privacy": "privacy",
        "finalize_with_warnings": "finalize_with_warnings",
        "end": END,
    })
    builder.add_conditional_edges("refinement", route_after_refinement, {
        "planner": "planner",
        "end": END,
    })
    builder.add_conditional_edges("privacy", route_after_privacy, {
        "report": "report",
        "finalize_with_warnings": "finalize_with_warnings",
    })
    builder.add_edge("report", END)
    builder.add_edge("finalize_with_warnings", END)
    builder.add_edge("unsupported_request", END)

    graph = builder.compile(
        checkpointer=checkpointer,
        store=store,
    )
    return graph


async def build_graph_with_postgres(database_url: str):
    """Build graph backed by PostgreSQL checkpointer and store."""
    if not _POSTGRES_AVAILABLE:
        raise RuntimeError("PostgreSQL checkpointer/store not available. Install langgraph-checkpoint-postgres.")

    checkpointer = AsyncPostgresSaver(conn_string=database_url)
    await checkpointer.setup()
    store = PostgresStore(conn_string=database_url)
    await store.setup()
    return build_graph(checkpointer=checkpointer, store=store)


def build_graph_in_memory():
    """Build graph with in-memory checkpointer and store (dev mode)."""
    return build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
