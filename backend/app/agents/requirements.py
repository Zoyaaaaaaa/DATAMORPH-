"""Requirement & Intent Agent — translates user requests into formal specs."""

from __future__ import annotations

import logging

from app.agents.base import BaseAgent
from app.config import settings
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
            AmbiguousConstraintError,
            extract_conditional_rules,
            extract_cross_column_rules,
            extract_explicit_columns,
            extract_field_constraints,
            extract_paired_dependencies,
            extract_target_rows,
        )

        inferred_target_rows = (
            state.requested_target_rows
            if state.requested_target_rows is not None
            else extract_target_rows(state.user_request)
        )
        if inferred_target_rows is not None and not (
            1 <= inferred_target_rows <= settings.MAX_GENERATION_ROWS
        ):
            state.error = (
                f"Requested row count must be between 1 and "
                f"{settings.MAX_GENERATION_ROWS:,}."
            )
            state.next_agent = "end"
            return state

        # Determine schema columns & explicit field constraints
        cols: list[str] = []
        is_strict_schema = False
        if state.dataset_profile and state.dataset_profile.dataset_summary:
            cols = list(state.dataset_profile.dataset_summary.get("column_names") or [])
            is_strict_schema = bool(state.dataset_profile.dataset_summary.get("strict_schema"))
        if not cols:
            cols, is_strict_schema = extract_explicit_columns(state.user_request)

        try:
            parsed_field_constraints = extract_field_constraints(state.user_request, cols)
            parsed_cross_rules = extract_cross_column_rules(state.user_request, cols)
            cond_fc_hints: Dict[str, Dict[str, Any]] = {
                k: dict(v) for k, v in parsed_field_constraints.items()
            }
            if state.dataset_profile and state.dataset_profile.distributions:
                for d_col, d_info in state.dataset_profile.distributions.items():
                    if (
                        isinstance(d_info, dict)
                        and d_info.get("type") == "categorical"
                        and int(d_info.get("unique") or 0) <= 15
                        and isinstance(d_info.get("top"), dict)
                        and d_info["top"]
                        and not cond_fc_hints.get(d_col, {}).get("allowed_values")
                    ):
                        cond_fc_hints.setdefault(d_col, {})["allowed_values"] = list(d_info["top"].keys())
            parsed_conditional_rules = extract_conditional_rules(
                state.user_request, cols, cond_fc_hints
            )
            parsed_paired_deps = extract_paired_dependencies(state.user_request, cols)
        except AmbiguousConstraintError as exc:
            state.error = str(exc)
            state.next_agent = "end"
            return state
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
                    conditional_rules=parsed_conditional_rules,
                    paired_constraints=parsed_paired_deps,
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
            if req.target_rows is None or not (
                1 <= req.target_rows <= settings.MAX_GENERATION_ROWS
            ):
                state.error = (
                    f"Requested row count must be between 1 and "
                    f"{settings.MAX_GENERATION_ROWS:,}."
                )
                state.next_agent = "end"
                return state

            if required_cols and (is_strict_schema or not req.required_columns):
                req.required_columns = required_cols
            if req.required_columns and len(req.required_columns) > len(cols):
                cols = list(req.required_columns)
                try:
                    parsed_field_constraints = extract_field_constraints(state.user_request, cols)
                    parsed_cross_rules = extract_cross_column_rules(state.user_request, cols)
                    parsed_conditional_rules = extract_conditional_rules(
                        state.user_request, cols, parsed_field_constraints
                    )
                    parsed_paired_deps = extract_paired_dependencies(state.user_request, cols)
                except AmbiguousConstraintError as exc:
                    state.error = str(exc)
                    state.next_agent = "end"
                    return state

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

            # Extract conditional rules against the final merged field_constraints as well
            merged_cond_fc = dict(cond_fc_hints)
            for k, v in (req.field_constraints or {}).items():
                merged_cond_fc.setdefault(k, {}).update(v)
            final_cond_rules = extract_conditional_rules(
                state.user_request, cols, merged_cond_fc or parsed_field_constraints
            )
            if final_cond_rules or parsed_conditional_rules:
                existing_cond = list(req.conditional_rules or [])
                for r in [*parsed_conditional_rules, *final_cond_rules]:
                    if r not in existing_cond:
                        existing_cond.append(r)
                req.conditional_rules = existing_cond

            if parsed_paired_deps:
                req.paired_constraints = parsed_paired_deps

            # Re-run model validators after merging deterministic rules
            req = GenerationRequirement.model_validate(req.model_dump())

            # Fetch realistic entity sample pools & paired mappings from LLM
            if not state.dataset_path and cols:
                paired_col_names = {c for dep in (req.paired_constraints or []) for c in dep.get("columns", [])}
                semantic_parent_pairs = self._infer_semantic_parent_pairs(
                    cols, req.paired_constraints, req.field_constraints
                )
                unconstrained_entity_cols = [
                    c for c in cols
                    if (
                        c not in req.field_constraints
                        or (
                            not req.field_constraints[c].get("allowed_values")
                            and not req.field_constraints[c].get("id_prefix")
                            and "digit_length" not in req.field_constraints[c]
                            and not req.field_constraints[c].get("format_type")
                            and "min" not in req.field_constraints[c]
                            and "date_min" not in req.field_constraints[c]
                            and not any(w in c.lower() for w in ("date", "age", "amount", "price", "salary", "count", "guests", "phone", "zip", "email"))
                        )
                    )
                    and c not in paired_col_names
                ]
                if (unconstrained_entity_cols or req.paired_constraints or semantic_parent_pairs) and self.llm is not None:
                    hints, resolved_pairs, paired_sem_hints = await self._fetch_semantic_hints(
                        state,
                        unconstrained_entity_cols,
                        req.paired_constraints,
                        req.field_constraints,
                        semantic_parent_pairs,
                    )
                    req.semantic_hints = hints
                    req.paired_semantic_hints = paired_sem_hints
                    if resolved_pairs:
                        req.paired_constraints = resolved_pairs

            state.requirement = req
            self.record_log(
                state,
                f"Parsed requirement: operation={req.operation}, target_rows={req.target_rows}, "
                f"required_columns={req.required_columns}, constrained_fields={list((req.field_constraints or {}).keys())}, "
                f"cross_column_rules={req.cross_column_rules}, conditional_rules={len(req.conditional_rules)}, "
                f"paired_constraints={len(req.paired_constraints)}",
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
            state.next_agent = "end"

        return state

    @staticmethod
    def _infer_semantic_parent_pairs(
        cols: list[str],
        paired_constraints: list[dict] | None = None,
        field_constraints: dict[str, dict] | None = None,
    ) -> list[tuple[str, str]]:
        """Detect parent->child entity relationships like merchant_category->merchant_name or department->position."""
        fc_map = field_constraints or {}
        already_paired = {c for dep in (paired_constraints or []) for c in dep.get("columns", [])}
        cols_l = {c.lower(): c for c in cols}
        pairs: list[tuple[str, str]] = []

        def _is_unconstrained_entity(col: str) -> bool:
            if col in already_paired:
                return False
            fc = fc_map.get(col) or {}
            return not fc.get("allowed_values") and not fc.get("id_prefix") and not fc.get("format_type")

        # 1. Prefix-matched pairs: <prefix>_category / <prefix>_type -> <prefix>_name
        for col in cols:
            cl = col.lower()
            for suffix in ("_category", "_type"):
                if cl.endswith(suffix):
                    prefix = cl[: -len(suffix)]
                    target_name = cols_l.get(f"{prefix}_name")
                    if target_name and _is_unconstrained_entity(target_name):
                        pairs.append((col, target_name))

        # 2. Well-known hierarchy pairs (generic across schemas)
        hierarchy = [
            (("department", "dept"), ("position", "role", "job_title", "title")),
            (("country",), ("state", "city")),
            (("state",), ("city",)),
            (("category", "industry", "sector"), ("product_name", "merchant_name", "brand", "company_name")),
        ]
        for parent_names, child_names in hierarchy:
            p_col = next((cols_l[p] for p in parent_names if p in cols_l), None)
            if not p_col:
                continue
            for c_name in child_names:
                c_col = cols_l.get(c_name)
                if c_col and _is_unconstrained_entity(c_col) and (p_col, c_col) not in pairs:
                    pairs.append((p_col, c_col))

        return pairs

    async def _fetch_semantic_hints(
        self,
        state: GraphState,
        entity_cols: list[str],
        paired_deps: list[dict] | None = None,
        field_constraints: dict[str, dict] | None = None,
        semantic_parent_pairs: list[tuple[str, str]] | None = None,
    ) -> tuple[dict[str, list[str]], list[dict], dict[str, dict]]:
        import re
        from pydantic import BaseModel, Field

        class ColumnSamplePool(BaseModel):
            column_name: str
            sample_values: list[str] = Field(default_factory=list)

        class PairedKV(BaseModel):
            key: str
            value: str

        class PairedColumnMapping(BaseModel):
            key_column: str
            value_column: str
            pairs: list[PairedKV] = Field(default_factory=list)

        class CategoryGroupPool(BaseModel):
            parent_value: str
            child_values: list[str] = Field(default_factory=list)

        class SemanticParentChildPool(BaseModel):
            key_column: str
            value_column: str
            groups: list[CategoryGroupPool] = Field(default_factory=list)

        class SemanticDomainHints(BaseModel):
            pools: list[ColumnSamplePool] = Field(default_factory=list)
            paired_mappings: list[PairedColumnMapping] = Field(default_factory=list)
            parent_child_pools: list[SemanticParentChildPool] = Field(default_factory=list)

        fc_map = field_constraints or {}
        deps = paired_deps or []
        dep_summary = []
        for dep in deps:
            dep_cols = dep.get("columns", [])
            if len(dep_cols) >= 2:
                k_col, v_col = dep_cols[0], dep_cols[1]
                k_allowed = (fc_map.get(k_col) or {}).get("allowed_values", [])
                v_pat = (fc_map.get(v_col) or {}).get("pattern", "")
                dep_summary.append({
                    "key_column": k_col,
                    "value_column": v_col,
                    "required_keys": k_allowed,
                    "value_pattern": v_pat,
                    "seed_examples": dep.get("mapping", {}),
                })

        parent_child_summary = []
        for k_col, v_col in (semantic_parent_pairs or []):
            parent_child_summary.append({
                "key_column": k_col,
                "value_column": v_col,
                "parent_values": (fc_map.get(k_col) or {}).get("allowed_values", []),
            })

        sys_p = (
            "Given domain context and column names, return 8-12 realistic, diverse sample values "
            "for each independent descriptive column, accurate paired key->value mappings for explicit "
            "paired dependencies, AND for any parent->child semantic column pairs, return 4-6 realistic "
            "child values per parent value so values stay semantically coherent (e.g. merchants match category, roles match department)."
        )
        usr_p = (
            f"Domain context:\n{state.user_request}\n"
            f"Independent columns needing realistic entity values: {entity_cols}\n"
            f"Paired column dependencies needing exact mappings: {dep_summary}\n"
            f"Parent->child semantic column pairs needing category-aligned value pools: {parent_child_summary}"
        )
        res = await self.ainvoke_structured(
            sys_p, usr_p, SemanticDomainHints, fallback=SemanticDomainHints(), state=state
        )

        pools = {
            p.column_name: [v.strip() for v in p.sample_values if str(v).strip()]
            for p in (res.pools or [])
            if p.column_name and p.sample_values
        }

        paired_semantic_hints: dict[str, dict] = {}
        for item in (res.parent_child_pools or []):
            if not item.key_column or not item.value_column or not item.groups:
                continue
            group_map = {}
            for grp in item.groups:
                p_val = str(grp.parent_value).strip()
                c_vals = [str(v).strip() for v in (grp.child_values or []) if str(v).strip()]
                if p_val and c_vals:
                    group_map[p_val] = c_vals
            if group_map:
                paired_semantic_hints[item.value_column] = {
                    "key_column": item.key_column,
                    "pools": group_map,
                }

        updated_deps: list[dict] = []
        llm_pair_map = {(m.key_column, m.value_column): m.pairs for m in (res.paired_mappings or [])}
        for dep in deps:
            dep_cols = dep.get("columns", [])
            if len(dep_cols) < 2:
                updated_deps.append(dep)
                continue
            k_col, v_col = dep_cols[0], dep_cols[1]
            merged_map = dict(dep.get("mapping") or {})
            v_fc = fc_map.get(v_col) or {}
            v_regex = re.compile(v_fc["pattern"]) if v_fc.get("pattern") else None
            v_allowed = set(v_fc["allowed_values"]) if v_fc.get("allowed_values") else None

            for pair in llm_pair_map.get((k_col, v_col), []):
                k_val = str(pair.key).strip()
                v_val = str(pair.value).strip()
                if not k_val or not v_val:
                    continue
                if v_regex and not v_regex.match(v_val):
                    continue
                if v_allowed and v_val not in v_allowed:
                    continue
                # Explicit prompt examples take precedence if already present
                if k_val not in merged_map:
                    merged_map[k_val] = v_val

            updated_deps.append({
                "columns": dep_cols,
                "mapping": merged_map,
                "source": "llm+prompt" if merged_map else dep.get("source", "prompt"),
            })

        return pools, updated_deps, paired_semantic_hints


requirement_agent = RequirementAgent()
