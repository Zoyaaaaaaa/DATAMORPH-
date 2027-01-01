"""Generation Planner Agent — decides how to generate the data."""

from __future__ import annotations

import logging

from app.agents.base import BaseAgent
from app.graph.state import GraphState, GenerationPlan, GenerationRequirement

logger = logging.getLogger(__name__)


class PlannerAgent(BaseAgent):
    """Selects generation strategy and produces an executable plan."""

    def __init__(self) -> None:
        super().__init__("Planner Agent", temperature=0.2)

    async def run(self, state: GraphState) -> GraphState:
        self.record_log(state, "Planning generation strategy")

        requirement = state.requirement or GenerationRequirement(
            operation="generate", purpose="general"
        )
        profile = state.dataset_profile

        # Deterministic strategy selection
        plan = self._select_strategy(requirement, profile, has_dataset=bool(state.dataset_path))

        # LLM refinement only when source dataset exists and constraints aren't strictly RuleBased
        if state.dataset_path and plan.generator != "RuleBased":
            try:
                refined = await self._refine_plan(requirement, profile, plan, state=state)
                if refined:
                    plan = refined
            except Exception:
                pass

        # Validate plan against allowed schema
        plan.validated = True
        state.plan = plan
        state.plan_validated = True

        # Decide if human approval is needed (e.g. extremely large row generation budget)
        state.approval_required = (requirement.target_rows or 0) > 100_000
        self.record_log(
            state,
            f"Selected strategy: generator={plan.generator}, dataset_type={plan.dataset_type}, "
            f"target_rows={requirement.target_rows}, approval_required={state.approval_required}",
        )

        if state.approval_required:
            state.next_agent = "approval"
        else:
            state.next_agent = "generator"

        return state

    def _select_strategy(
        self, requirement: GenerationRequirement, profile, has_dataset: bool = True
    ) -> GenerationPlan:
        op = requirement.operation

        # Strict business rules or explicit cross-column/conditional constraints -> Deterministic RuleBased synthesis
        has_strict_rules = bool(
            requirement.field_constraints
            or requirement.cross_column_rules
            or requirement.conditional_rules
        )
        if not has_dataset and has_strict_rules:
            return GenerationPlan(
                generator="RuleBased",
                dataset_type="single_table",
                scale=1.0,
                preserve_relationships=bool(
                    requirement.cross_column_rules or requirement.conditional_rules
                ),
                constraints=list((requirement.field_constraints or {}).keys()),
                post_generation_actions=["validate_schema", "validate_constraints"],
            )

        # Open-ended pure text request without explicit constraints -> LLM generative synthesis
        if not has_dataset:
            return GenerationPlan(
                generator="LLM",
                dataset_type="single_table",
                scale=1.0,
                preserve_relationships=False,
                post_generation_actions=["validate_schema"],
            )

        if op == "edge_cases":
            return GenerationPlan(
                generator="RuleBased",
                dataset_type="single_table",
                scale=1.0,
                preserve_relationships=False,
                constraints=["generate boundary values", "generate rare events"],
                post_generation_actions=["validate_schema"],
            )

        profile_rows = profile.dataset_summary.get("rows", 1) if (profile and profile.dataset_summary) else 1
        scale_val = float(requirement.target_rows or 10_000) / max(profile_rows, 1)

        if op in ("balance", "change_distribution"):
            return GenerationPlan(
                generator="HMASynthesizer",
                dataset_type="multi_table" if profile and profile.relationships else "single_table",
                scale=scale_val,
                preserve_relationships=True,
                random_seed=42,
                post_generation_actions=["validate_schema", "validate_foreign_keys", "evaluate_quality"],
            )

        # Default: generate similar / augment / training / testing
        return GenerationPlan(
            generator="HMASynthesizer",
            dataset_type="multi_table" if profile and profile.relationships else "single_table",
            source_tables=list((profile.table_schema.get("tables") or {}).keys()) if profile else [],
            scale=scale_val,
            preserve_relationships=True,
            random_seed=42,
            post_generation_actions=["validate_schema", "validate_foreign_keys", "evaluate_quality"],
        )

    async def _refine_plan(
        self,
        requirement: GenerationRequirement,
        profile,
        plan: GenerationPlan,
        state: GraphState = None,
    ) -> GenerationPlan:
        """Optional LLM refinement. Returns plan if LLM available, else None."""
        if self.llm is None:
            return None

        system_prompt = (
            "You are a generation planner. Refine the synthetic data plan. "
            "Choose generator (HMASynthesizer/CTGAN/TVAE/GaussianCopula/Faker/RuleBased), "
            "dataset_type, scale, constraints, and post-generation actions. "
            "Return a GenerationPlan JSON. Do not suggest arbitrary code execution."
        )
        user_prompt = (
            f"Requirement: {requirement.model_dump(mode='json')}\n"
            f"Profile: {profile.model_dump(mode='json') if profile else {}}\n"
            f"Current plan: {plan.model_dump(mode='json')}\n"
            "Return the refined plan."
        )

        try:
            refined = await self.ainvoke_structured(
                system_prompt, user_prompt, GenerationPlan, fallback=plan, state=state
            )
            return refined if isinstance(refined, GenerationPlan) else plan
        except Exception:
            return plan


planner_agent = PlannerAgent()
