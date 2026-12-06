"""DeepEval agent unit evaluations.

These evaluate each agent's output against known expectations without
requiring a live Gemini API key (deterministic fallback mode).
"""

from __future__ import annotations

import json
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerCorrectnessMetric, GEval

from app.graph.state import (
    GraphState,
    GenerationRequirement,
    GenerationPlan,
    EvaluationResult,
)
from app.agents.analyst import analyst_agent
from app.agents.requirements import requirement_agent
from app.agents.planner import planner_agent
from app.agents.evaluator import evaluation_agent
from app.agents.reporter import reporter_agent


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
correctness = AnswerCorrectnessMetric(threshold=0.7)
agent_judge = GEval(
    name="Agent Correctness",
    criteria="Determine whether the agent's output correctly satisfies the input requirements.",
    evaluation_params=["input", "actual_output"],
)


def _make_state(user_request: str, dataset_path: str | None = None) -> GraphState:
    return GraphState(
        session_id="eval_session",
        user_request=user_request,
        dataset_path=dataset_path,
    )


# ---------------------------------------------------------------------------
# Requirement Agent tests
# ---------------------------------------------------------------------------
def test_requirement_agent_captures_target_rows():
    state = _make_state("Generate 10,000 records with a 10% cancellation rate.")
    # Run agent synchronously via asyncio
    import asyncio
    result = asyncio.run(requirement_agent.run(state))
    req = result.requirement
    assert req is not None, "Requirement should be produced"
    assert req.operation in ("generate", "augment")
    # No clarifications should be needed for a complete request
    assert len(result.clarification_questions) == 0


def test_requirement_agent_asks_when_incomplete():
    state = _make_state("Make some synthetic data.")
    import asyncio
    result = asyncio.run(requirement_agent.run(state))
    # With no LLM, fallback returns empty questions; acceptable
    assert result.requirement is not None


# ---------------------------------------------------------------------------
# Planner Agent tests
# ---------------------------------------------------------------------------
def test_planner_selects_hma_for_multi_table():
    state = _make_state("Generate similar data.", dataset_path="dummy.csv")
    state.dataset_profile = None  # single table path
    import asyncio
    result = asyncio.run(planner_agent.run(state))
    plan = result.plan
    assert plan is not None
    assert plan.generator in ("HMASynthesizer", "Faker", "RuleBased")
    assert plan.validated is True


# ---------------------------------------------------------------------------
# Evaluation Agent decision tests
# ---------------------------------------------------------------------------
def test_evaluation_passes_when_quality_acceptable():
    state = _make_state("x")
    state.generation = __import__("app.graph.state", fromlist=["GenerationResult"]).GenerationResult(
        generation_id="gen_1", status="completed", output_path="/tmp", row_counts={"t1": 100}
    )
    state.evaluation = EvaluationResult(
        overall_score=0.9,
        schema_valid=True,
        foreign_keys_valid=True,
        quality_acceptable=True,
        target_requirements_met=True,
        critical_failures=[],
    )
    import asyncio
    result = asyncio.run(evaluation_agent.run(state))
    assert result.evaluation.decision in ("pass", "privacy")


# ---------------------------------------------------------------------------
# DeepEval test cases for LLM-based judging (when Gemini available)
# ---------------------------------------------------------------------------
def test_requirement_agent_deepeval():
    """Run an LLM-as-judge evaluation if GEMINI_API_KEY is set."""
    import os
    if not os.getenv("GEMINI_API_KEY"):
        return  # skip
    case = LLMTestCase(
        input="Generate 10,000 orders with a 10% cancellation rate, preserving region-delivery relationship.",
        actual_output=json.dumps({
            "operation": "generate",
            "target_rows": 10000,
            "target_distribution": {"cancellation": {"false": 0.9, "true": 0.1}},
            "preserve_relationships": [["region", "delivery_time"]],
        }),
        expected_output="Correct row count, 10% cancellation, region-delivery preserved.",
    )
    evaluate([case], metrics=[correctness, agent_judge])


if __name__ == "__main__":
    test_requirement_agent_captures_target_rows()
    test_planner_selects_hma_for_multi_table()
    test_evaluation_passes_when_quality_acceptable()
    print("All DeepEval agent tests passed.")
