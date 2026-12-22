"""Requirement & Intent Agent — translates user requests into formal specs."""

from __future__ import annotations

import logging

from app.agents.base import BaseAgent
from app.graph.state import GraphState, GenerationRequirement

logger = logging.getLogger(__name__)


class RequirementAgent(BaseAgent):
    """Converses with the user and translates requests into formal specifications."""

    def __init__(self) -> None:
        super().__init__("Requirement Agent", temperature=0.3)

    async def run(self, state: GraphState) -> GraphState:
        self.record_log(state, "Translating user request into formal specification")

        # If we already have a clarified requirement from an in-flight clarification, skip re-interpretation
        if state.requirement and state.user_clarification_answer and not state.clarification_needed:
            state.next_agent = "planner"
            return state

        system_prompt = (
            "You translate a user's synthetic data request into a formal specification. "
            "Understand these operations: generate (new similar data), augment (add rows), "
            "balance (fix class ratios), edge_cases (rare/invalid records), "
            "change_distribution, from_scratch (schema only), training, testing, privacy_preserving. "
            "Output ONLY a JSON object matching the schema. Ask clarifying questions ONLY if "
            "missing info materially affects the output (e.g., row count, target distribution). "
            "If the request is complete, set clarification_questions to [].\n\n"
            "IMPORTANT: For field_constraints, only add constraints for columns that are "
            "EXPLICITLY mentioned in the user request with that constraint. "
            "Do NOT apply numeric/date ranges to all columns. For example:\n"
            "- 'Age between 18 and 75' -> apply min/max ONLY to the 'age' column\n"
            "- 'Monthly spend between 1000 and 50000' -> apply min/max ONLY to the 'monthly_spend' column\n"
            "- 'Churned is 0 or 1' -> apply allowed_values ONLY to the 'churned' column\n"
            "If a column is not explicitly mentioned in the constraint, do NOT add it to field_constraints."
        )

        context = f"User request: {state.user_request}\n"
        if state.dataset_profile:
            context += f"\nDataset profile: {state.dataset_profile.model_dump(mode='json')}\n"

        user_prompt = (
            context +
            "\nTranslate into a GenerationRequirement JSON with fields: "
            "operation, target_rows, target_distribution, preserve_relationships, "
            "purpose, constraints, ambiguities, clarification_questions."
        )

        from app.tools.constraints import (
            extract_cross_column_rules,
            extract_explicit_columns,
            extract_field_constraints,
            extract_target_rows,
        )

        inferred_target_rows = extract_target_rows(state.user_request)

        # Determine schema columns & explicit field constraints
        cols: list[str] = []
        is_strict_schema = False
        if state.dataset_profile and state.dataset_profile.dataset_summary:
            cols = list(state.dataset_profile.dataset_summary.get("column_names") or [])
            is_strict_schema = bool(state.dataset_profile.dataset_summary.get("strict_schema"))
        if not cols:
            cols, is_strict_schema = extract_explicit_columns(state.user_request)

        parsed_field_constraints = extract_field_constraints(state.user_request, cols)
        parsed_cross_rules = extract_cross_column_rules(state.user_request, cols)
        required_cols = cols if (is_strict_schema or not state.dataset_path) else []

        req_lower = state.user_request.lower()
        inferred_op = "generate"
        if "balanc" in req_lower:
            inferred_op = "balance"
        elif "edge" in req_lower:
            inferred_op = "edge_cases"
        elif "privac" in req_lower:
            inferred_op = "privacy_preserving"
        elif "augment" in req_lower:
            inferred_op = "augment"

        try:
            req = await self.ainvoke_structured(
                system_prompt,
                user_prompt,
                GenerationRequirement,
                fallback=GenerationRequirement(
                    operation=inferred_op,
                    purpose="general",
                    target_rows=inferred_target_rows or 25,
                    required_columns=required_cols,
                    field_constraints=parsed_field_constraints,
                    cross_column_rules=parsed_cross_rules,
                    ambiguities=["LLM unavailable; using deterministic specification parser"],
                ),
                state=state,
            )

            if req.operation == "generate" and inferred_op != "generate":
                req.operation = inferred_op
            if inferred_target_rows:
                req.target_rows = inferred_target_rows
            elif not req.target_rows:
                req.target_rows = 25

            if required_cols and not req.required_columns:
                req.required_columns = required_cols
            if parsed_field_constraints:
                merged_fc = dict(req.field_constraints or {})
                for k, v in parsed_field_constraints.items():
                    merged_fc.setdefault(k, {}).update(v)
                    if "date_min" in v or "date_max" in v:
                        merged_fc[k].pop("min", None)
                        merged_fc[k].pop("max", None)
                if cols:
                    merged_fc = {k: v for k, v in merged_fc.items() if k in cols}
                req.field_constraints = merged_fc
            if parsed_cross_rules:
                existing = req.cross_column_rules or []
                for r in parsed_cross_rules:
                    if r not in existing:
                        existing.append(r)
                req.cross_column_rules = existing

            # Re-run model validators after merging deterministic rules
            req = GenerationRequirement.model_validate(req.model_dump())

            # Fetch realistic entity sample pools from LLM for descriptive string columns without enums
            if not state.dataset_path and cols:
                unconstrained_entity_cols = [
                    c for c in cols
                    if c not in req.field_constraints
                    or (
                        not req.field_constraints[c].get("allowed_values")
                        and not req.field_constraints[c].get("id_prefix")
                        and "min" not in req.field_constraints[c]
                        and "date_min" not in req.field_constraints[c]
                        and not any(w in c.lower() for w in ("date", "age", "amount", "price", "salary", "count", "guests"))
                    )
                ]
                if unconstrained_entity_cols and self.llm is not None:
                    req.semantic_hints = await self._fetch_semantic_hints(
                        state, unconstrained_entity_cols
                    )

            state.requirement = req
            self.record_log(
                state,
                f"Parsed requirement: operation={req.operation}, target_rows={req.target_rows}, "
                f"required_columns={req.required_columns}, constrained_fields={list((req.field_constraints or {}).keys())}, "
                f"cross_column_rules={req.cross_column_rules}",
            )
            state.clarification_questions = req.clarification_questions
            state.clarification_needed = len(req.clarification_questions) > 0

            if state.clarification_needed:
                state.next_agent = "clarification"
            else:
                state.next_agent = "planner"

        except Exception as exc:  # noqa: BLE001
            logger.exception("Requirement Agent failed")
            state.error = f"Requirement Agent error: {exc}"
            state.next_agent = "planner"  # proceed with defaults

        return state

    async def _fetch_semantic_hints(
        self, state: GraphState, entity_cols: list[str]
    ) -> dict[str, list[str]]:
        from pydantic import BaseModel, Field

        class ColumnSamplePool(BaseModel):
            column_name: str
            sample_values: list[str] = Field(default_factory=list)

        class SemanticDomainHints(BaseModel):
            pools: list[ColumnSamplePool] = Field(default_factory=list)

        sys_p = (
            "Given domain context and column names, return 8-12 realistic, diverse sample values "
            "for each requested descriptive string column."
        )
        usr_p = f"Domain context:\n{state.user_request}\nColumns needing realistic entity names/values: {entity_cols}"
        res = await self.ainvoke_structured(
            sys_p, usr_p, SemanticDomainHints, fallback=SemanticDomainHints(), state=state
        )
        return {
            p.column_name: [v.strip() for v in p.sample_values if str(v).strip()]
            for p in (res.pools or [])
            if p.column_name and p.sample_values
        }


requirement_agent = RequirementAgent()
