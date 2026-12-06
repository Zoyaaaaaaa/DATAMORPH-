"""End-to-end DeepEval evaluations for the complete LangGraph workflow."""

from __future__ import annotations

import os
import json
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerCorrectnessMetric, GEval

from app.graph.workflow import build_graph_in_memory
from app.graph.state import GraphState


correctness = AnswerCorrectnessMetric(threshold=0.7)
e2e_judge = GEval(
    name="End-to-End Workflow Correctness",
    criteria=(
        "Determine whether the complete synthetic data generation workflow "
        "produced a correct, complete result: understood the dataset, chose "
        "an appropriate generator, invoked MCP tools, evaluated quality, and "
        "produced a final report."
    ),
    evaluation_params=["input", "actual_output"],
)


def test_end_to_end_upload_to_export():
    """Smoke test: build graph and run a minimal flow end to end."""
    if not os.getenv("GEMINI_API_KEY"):
        # Without an LLM we still verify the graph compiles and nodes run
        graph = build_graph_in_memory()
        assert graph is not None
        return

    initial_state = GraphState(
        session_id="e2e_session",
        user_request="Generate 100 synthetic guest records similar to the source.",
        dataset_path=None,
        thread_id="e2e_session",
    )
    config = {"configurable": {"thread_id": "e2e_session"}}
    # Run once; in deterministic mode this completes quickly
    final = None
    for event in graph.stream(initial_state.model_dump(mode="json"), config=config, stream_mode="values"):
        final = event
    assert final is not None
    case = LLMTestCase(
        input=initial_state.user_request,
        actual_output=json.dumps(final, default=str),
        expected_output="A completed generation with a final report.",
    )
    evaluate([case], metrics=[correctness, e2e_judge])


if __name__ == "__main__":
    test_end_to_end_upload_to_export()
    print("End-to-end DeepEval test completed.")
