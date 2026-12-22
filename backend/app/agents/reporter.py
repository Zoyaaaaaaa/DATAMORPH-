"""Reporting Agent — compiles results and recommendations."""

from __future__ import annotations

import logging

from app.agents.base import BaseAgent
from app.graph.state import GraphState

logger = logging.getLogger(__name__)


class ReporterAgent(BaseAgent):
    """Produces the final report with warnings and export references."""

    def __init__(self) -> None:
        super().__init__("Reporting Agent", temperature=0.3)

    async def run(self, state: GraphState) -> GraphState:
        self.record_log(state, "Compiling final report & execution trace")

        profile = state.dataset_profile
        generation = state.generation
        evaluation = state.evaluation
        requirement = state.requirement

        preview_rows = []
        columns = []
        if generation and generation.output_path:
            import pandas as pd
            from pathlib import Path
            synth_csv = Path(generation.output_path) / "synthetic.csv"
            if synth_csv.exists():
                try:
                    df = pd.read_csv(synth_csv)
                    columns = list(df.columns)
                    preview_rows = df.head(100).replace({float("nan"): None}).to_dict(orient="records")
                except Exception:
                    pass

        report = {
            "session_id": state.session_id,
            "user_request": state.user_request,
            "operation": requirement.operation if requirement else "unknown",
            "decision": evaluation.decision if evaluation else "not_run",
            "quality_score": evaluation.overall_score if (evaluation and evaluation.overall_score is not None) else 0.0,
            "privacy_evaluation": evaluation.privacy_evaluation if evaluation else {},
            "nodes_executed": list(state.nodes_executed),
            "dataset_profile": profile.model_dump(mode="json") if profile else None,
            "generation": {
                "status": generation.status if generation else "not_run",
                "generation_id": generation.generation_id if generation else None,
                "output_path": generation.output_path if generation else None,
                "tables": generation.tables if generation else [],
                "row_counts": generation.row_counts if generation else {},
                "columns": columns,
                "preview_rows": preview_rows,
                "error": generation.error if generation else None,
            },
            "evaluation": {
                "decision": evaluation.decision if evaluation else "not_run",
                "quality_score": evaluation.overall_score if evaluation else None,
                "properties": evaluation.properties if evaluation else [],
                "schema_valid": evaluation.schema_valid if evaluation else False,
                "foreign_keys_valid": evaluation.foreign_keys_valid if evaluation else False,
                "quality_acceptable": evaluation.quality_acceptable if evaluation else False,
                "critical_failures": evaluation.critical_failures if evaluation else [],
                "target_requirements_met": evaluation.target_requirements_met if evaluation else False,
                "privacy_pass": evaluation.privacy_pass if evaluation else False,
                "refinement_suggestions": evaluation.refinement_suggestions if evaluation else [],
            },
            "iterations": state.iteration,
            "tool_call_count": state.tool_call_count,
            "execution_logs": state.execution_logs,
            "warnings": [],
            "recommendations": [],
        }

        if evaluation and evaluation.decision == "fail":
            report["warnings"].append("Generation failed quality checks.")
            report["recommendations"].append("Review critical failures and adjust the generation plan.")
        if evaluation and evaluation.decision == "needs_human_review":
            report["warnings"].append("Max iterations reached; human review recommended.")
        if state.generation_error:
            report["warnings"].append(f"Generation error: {state.generation_error}")

        state.final_report = report
        state.completed = True
        state.next_agent = "end"
        return state


reporter_agent = ReporterAgent()
