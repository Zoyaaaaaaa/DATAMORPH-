"""LangGraph routing functions — decide which node to execute next.

Receive GraphState objects directly (typed StateGraph).
"""

from app.graph.state import GraphState


def route_after_input(state: GraphState) -> str:
    if state.error:
        return "end"
    if not state.capability_check:
        return "capability_check"
    if not state.capability_check.supported:
        return "unsupported_request"
    return "data_analyst"


def route_after_requirement(state: GraphState) -> str:
    if state.error:
        return "end"
    if state.clarification_needed:
        return "clarification"
    if state.capability_check and not state.capability_check.supported:
        return "unsupported_request"
    return "planner"


def route_after_capability_check(state: GraphState) -> str:
    if state.error:
        return "end"
    if state.capability_check and not state.capability_check.supported:
        return "unsupported_request"
    return "data_analyst"


def route_after_planner(state: GraphState) -> str:
    if state.error:
        return "end"
    if state.approval_required:
        return "approval"
    return "generator"


def route_after_approval(state: GraphState) -> str:
    if state.error:
        return "end"
    if state.user_approved is True:
        return "generator"
    if state.user_approved is False:
        return "planner"
    return "approval_wait"


def route_after_generation(state: GraphState) -> str:
    if state.error and not state.generation:
        return "evaluation"
    if state.generation_error:
        return "evaluation"
    return "evaluation"


def route_after_evaluation(state: GraphState) -> str:
    if state.error:
        return "end"
    eval_result = state.evaluation
    if not eval_result:
        return "end"

    # Do not loop blindly on hard failures, generation crashes, or max iterations
    if (
        state.iteration >= state.max_iterations
        or eval_result.decision == "fail"
        or state.generation_error
        or (state.generation and state.generation.status == "failed")
    ):
        # Still run privacy evaluation before finalizing for safety audit
        return "privacy"

    if eval_result.critical_failures:
        # Run privacy before refinement/finalize to audit any PII even in low-quality data
        return "privacy"

    if eval_result.target_requirements_met and eval_result.quality_acceptable:
        return "privacy"

    # Always route to privacy for safety audit, regardless of quality
    return "privacy"


def route_after_refinement(state: GraphState) -> str:
    if state.error:
        return "end"
    return "planner"


def route_after_privacy(state: GraphState) -> str:
    """After privacy evaluation, route to report or finalize based on evaluation decision."""
    eval_result = state.evaluation
    if not eval_result:
        return "report"

    # If evaluation had critical failures or max iterations reached, finalize with warnings
    if (
        state.iteration >= state.max_iterations
        or eval_result.decision == "fail"
        or state.generation_error
        or (state.generation and state.generation.status == "failed")
        or eval_result.critical_failures
    ):
        return "finalize_with_warnings"

    return "report"
