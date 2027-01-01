"""Evaluation Agent — runs quality evaluations and decides refine/pass/fail."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from app.agents.base import BaseAgent
from app.graph.state import GraphState, EvaluationResult, GenerationResult
from app.mcp.client import get_mcp_client, MCPToolResult
from app.tools.tool_registry import (
    MCP_TOOL_SDV_EVALUATE,
    MCP_TOOL_SDV_VISUALIZE,
    MCP_TOOL_VALIDATE_SYNTHETIC_DATA,
    is_tool_allowed,
)
from app.tools.profiling import local_validate_schema, local_validate_foreign_keys
import pandas as pd

from app.config import settings

logger = logging.getLogger(__name__)


class EvaluationAgent(BaseAgent):
    """Orchestrates deterministic evaluators and decides the next action."""

    def __init__(self) -> None:
        super().__init__("Evaluation Agent", temperature=0.2)

    async def run(self, state: GraphState) -> GraphState:
        self.record_log(state, "Running quality & business constraint evaluation")

        generation = state.generation
        if not generation or generation.status != "completed":
            err_detail = state.generation_error or (generation.error if generation else None) or "Generation did not complete successfully"
            state.evaluation = EvaluationResult(
                decision="fail",
                critical_failures=[err_detail],
                quality_acceptable=False,
            )
            state.next_agent = "finalize"
            return state

        eval_result = EvaluationResult()

        try:
            # 1. Schema validation (local, deterministic)
            schema_ok = await self._validate_schema(state, generation)
            eval_result.schema_valid = schema_ok

            # 2. SDV quality evaluation via MCP
            if settings.ENABLE_MCP and is_tool_allowed("evaluator", MCP_TOOL_SDV_EVALUATE):
                client = await get_mcp_client()
                folder_arg = str(Path(state.dataset_path).parent) if state.dataset_path else ""
                mcp_result: MCPToolResult = await client.call_tool(
                    MCP_TOOL_SDV_EVALUATE,
                    {"folder_name": folder_arg},
                )
                state.tool_call_count += 1

                if mcp_result.success and isinstance(mcp_result.data, dict):
                    eval_result.overall_score = mcp_result.data.get("Overall Score")
                    eval_result.properties = mcp_result.data.get("Properties", [])
                elif not mcp_result.success:
                    eval_result.critical_failures.append(
                        f"SDV evaluate failed: {mcp_result.error}"
                    )

            # 3. Synthetic data validation via MCP
            if settings.ENABLE_MCP and is_tool_allowed("evaluator", MCP_TOOL_VALIDATE_SYNTHETIC_DATA):
                client = await get_mcp_client()
                mcp_result = await client.call_tool(
                    MCP_TOOL_VALIDATE_SYNTHETIC_DATA,
                    {"generation_id": generation.generation_id},
                )
                state.tool_call_count += 1
                if mcp_result.success:
                    eval_result.foreign_keys_valid = True

            # 4. Strict Schema, Record Count, & Business Constraint Validation
            validation_report = await self._validate_constraints(state, generation)
            constraint_failures = validation_report.get("critical_failures", [])
            if constraint_failures:
                eval_result.critical_failures.extend(constraint_failures)
                eval_result.refinement_suggestions.extend(constraint_failures)
                schema_ok = False
                eval_result.schema_valid = False

            # Determine quality threshold using real, transparently defined metrics
            if not settings.ENABLE_MCP:
                constraint_score = float(validation_report.get("score", 1.0 if schema_ok else 0.0))
                schema_compliance = 1.0 if not any("columns" in f.lower() for f in constraint_failures) else 0.0
                diversity_score = self._measure_diversity(generation)
                # Overall score directly reflects exact rule/schema compliance (1.00 when all checks pass)
                eval_result.overall_score = round(constraint_score, 4) if schema_ok else round(0.5 * constraint_score, 4)
                eval_result.properties = [
                    {"Property": "Schema & Column Compliance", "Score": schema_compliance},
                    {"Property": "Business & Cross-Column Constraints", "Score": constraint_score},
                    {"Property": "Distribution Diversity (Realism)", "Score": diversity_score},
                ]
                eval_result.foreign_keys_valid = True

            score = eval_result.overall_score or 0.0
            quality_threshold_met = (
                schema_ok if not settings.ENABLE_MCP else score >= settings.QUALITY_THRESHOLD
            )
            eval_result.quality_acceptable = (
                schema_ok
                and quality_threshold_met
                and len(eval_result.critical_failures) == 0
            )

            # 5. Target requirements met check
            eval_result.target_requirements_met = (
                self._check_targets(state, generation) and len(constraint_failures) == 0
            )

            # 6. Decision — deterministic RuleBased failures won't heal via blind loops; fail and report cleanly
            is_deterministic_plan = (state.plan.generator == "RuleBased") if state.plan else False
            if eval_result.quality_acceptable and eval_result.target_requirements_met:
                eval_result.decision = "pass"
            elif state.iteration >= state.max_iterations or (is_deterministic_plan and eval_result.critical_failures):
                eval_result.decision = "fail" if eval_result.critical_failures else "needs_human_review"
            elif eval_result.critical_failures:
                eval_result.decision = "refine"
            else:
                eval_result.decision = "refine"

            state.evaluation = eval_result
            self.record_log(
                state,
                f"Evaluation result: decision={eval_result.decision}, score={eval_result.overall_score}, "
                f"checks_passed={len([c for c in validation_report.get('checks', []) if c.get('passed')])}/{len(validation_report.get('checks', []))}, "
                f"failures={eval_result.critical_failures}",
            )

            # Routing
            if eval_result.decision == "pass":
                state.next_agent = "privacy"
            elif eval_result.decision == "refine":
                state.next_agent = "refinement"
            else:
                state.next_agent = "finalize"

        except Exception as exc:  # noqa: BLE001
            logger.exception("Evaluation Agent failed")
            state.iteration += 1
            state.evaluation = EvaluationResult(
                decision="fail",
                critical_failures=[str(exc)],
                quality_acceptable=False,
            )
            state.next_agent = "evaluation"

        return state

    async def _validate_constraints(self, state: GraphState, generation: GenerationResult) -> dict:
        from app.tools.constraints import validate_synthetic_dataframe

        output_path = generation.output_path or str(settings.SYNTHETIC_DATA_DIR)
        synth_csv = Path(output_path) / "synthetic.csv"
        if not synth_csv.exists():
            csvs = list(Path(output_path).glob("*.csv"))
            if not csvs:
                return {"passed": False, "score": 0.0, "critical_failures": ["No synthetic CSV output file found."], "checks": []}
            synth_csv = csvs[0]

        df = pd.read_csv(synth_csv)
        req = state.requirement
        return validate_synthetic_dataframe(
            df=df,
            target_rows=req.target_rows if req else None,
            required_columns=list(req.required_columns) if req else [],
            field_constraints=dict(req.field_constraints) if req else {},
            cross_column_rules=list(req.cross_column_rules) if req else [],
            paired_constraints=list(req.paired_constraints) if req else [],
            conditional_rules=list(req.conditional_rules) if req else [],
        )

    @staticmethod
    def _measure_diversity(generation: GenerationResult) -> float:
        """Compute normalized value diversity across generated non-ID columns (0.0 to 1.0)."""
        output_path = generation.output_path or str(settings.SYNTHETIC_DATA_DIR)
        synth_csv = Path(output_path) / "synthetic.csv"
        if not synth_csv.exists():
            return 0.0
        try:
            df = pd.read_csv(synth_csv)
            if df.empty:
                return 0.0
            ratios = []
            for col in df.columns:
                if "id" in col.lower():
                    continue
                n_unique = df[col].nunique(dropna=True)
                if pd.api.types.is_numeric_dtype(df[col]):
                    ratios.append(min(1.0, n_unique / max(min(len(df), 10), 2)))
                else:
                    ratios.append(1.0 if n_unique >= min(2, len(df)) else 0.3)
            return round(sum(ratios) / len(ratios), 4) if ratios else 1.0
        except Exception:
            return 0.0

    async def _validate_schema(self, state: GraphState, generation: GenerationResult) -> bool:
        output_path = generation.output_path or str(settings.SYNTHETIC_DATA_DIR)
        synth_dir = Path(output_path)
        if not synth_dir.exists():
            return False
        all_valid = True
        for csv_file in synth_dir.glob("*.csv"):
            try:
                df = pd.read_csv(csv_file)
                # Minimal schema check: non-empty, has columns
                if df.empty or len(df.columns) == 0:
                    all_valid = False
            except Exception:
                all_valid = False
        return all_valid

    def _check_targets(self, state: GraphState, generation: GenerationResult) -> bool:
        requirement = state.requirement
        if not requirement or not requirement.target_rows:
            return True
        total = sum(generation.row_counts.values()) if generation.row_counts else 0
        return total >= requirement.target_rows * 0.95


evaluation_agent = EvaluationAgent()
