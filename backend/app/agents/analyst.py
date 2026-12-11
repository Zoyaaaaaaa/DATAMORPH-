"""Data Analyst Agent — profiles and understands the user's dataset."""

from __future__ import annotations

import logging
from typing import Any

from app.agents.base import BaseAgent
from app.graph.state import GraphState, DatasetProfile
from app.tools.profiling import (
    local_inspect_dataset,
    local_profile_dataset,
    local_infer_schema,
    local_analyze_missing_values,
    local_analyze_distributions,
    local_analyze_correlations,
    local_detect_sensitive_columns,
    local_analyze_relationships,
)
from app.tools.tool_registry import get_tools_for_agent

logger = logging.getLogger(__name__)


class DataAnalystAgent(BaseAgent):
    """Understands what the user already has (dataset or schema)."""

    def __init__(self) -> None:
        super().__init__("Data Analyst Agent", temperature=0.2)
        self.allowed_tools = get_tools_for_agent("data_analyst")

    @staticmethod
    def _infer_columns_from_text(text: str) -> tuple[list[str], bool]:
        from app.tools.constraints import extract_explicit_columns

        t = (text or "").lower()

        # 1. Check for explicit schema / bulleted / inline column list
        explicit_cols, is_strict = extract_explicit_columns(text)
        if explicit_cols:
            if is_strict:
                return explicit_cols, True
            if not any("id" in c for c in explicit_cols):
                if "patient" in t:
                    explicit_cols.insert(0, "patient_id")
                elif "order" in t:
                    explicit_cols.insert(0, "order_id")
                elif "employee" in t:
                    explicit_cols.insert(0, "employee_id")
                elif any(w in t for w in ("loan", "applicant", "bank")):
                    explicit_cols.insert(0, "applicant_id")
                elif "customer" in t:
                    explicit_cols.insert(0, "customer_id")
                else:
                    explicit_cols.insert(0, "id")
            return explicit_cols, False

        # 2. Check for Credit Card / Fraud / Card Payments
        if any(w in t for w in ("credit card", "card_number", "debit card", "fraud", "cvv", "cardholder")):
            return ["transaction_id", "cardholder_name", "card_network", "merchant_category", "amount_usd", "country", "is_fraud"], False

        # 3. Check for Healthcare / Patients
        if any(w in t for w in ("patient", "health", "clinical", "medical", "hospital", "doctor", "disease")):
            return ["patient_id", "age", "gender", "blood_pressure_sys", "cholesterol", "condition", "status"], False

        # 4. Check for HR / Employee
        if any(w in t for w in ("employee", "staff", "workforce", "hr", "department")):
            return ["employee_id", "department", "salary", "experience_years", "performance_rating"], False

        # 5. Check for Finance / Banking / Loan
        if any(w in t for w in ("loan", "credit", "bank", "mortgage", "applicant")):
            return ["applicant_id", "credit_score", "annual_income", "loan_amount", "employment_type", "approval_status"], False

        # 6. Check for Customer / Loyalty / User / Churn
        if any(w in t for w in ("customer", "loyalty", "churn", "subscriber", "member", "client", "user")):
            return ["customer_id", "age", "city", "tier", "monthly_spend_inr", "churned"], False

        # 7. Check for E-commerce / Orders / Retail / Purchases
        if any(w in t for w in ("order", "ecommerce", "e-commerce", "retail", "cart", "product", "purchase", "transaction")):
            return ["order_id", "customer_id", "product_category", "amount", "payment_method", "order_status"], False

        # 8. Default Customer schema
        return ["customer_id", "age", "city", "tier", "monthly_spend_inr", "churned"], False

    async def _llm_infer_schema(self, state: GraphState) -> Optional[list[str]]:
        from pydantic import BaseModel, Field

        class InferredSchema(BaseModel):
            columns: list[str] = Field(default_factory=list)

        res = await self.ainvoke_structured(
            "You design clean snake_case tabular column names matching any domain described by the user.",
            f"User request:\n{state.user_request}\nReturn 5-8 appropriate snake_case column names.",
            InferredSchema,
            fallback=InferredSchema(columns=[]),
            state=state,
        )
        cols = [c.strip().lower().replace(" ", "_") for c in (res.columns or []) if c.strip()]
        return cols if len(cols) >= 2 else None

    async def run(self, state: GraphState) -> GraphState:
        self.record_log(state, "Starting dataset analysis")
        if not state.dataset_path:
            self.record_log(state, "No dataset path provided; extracting schema from prompt")
            from app.tools.constraints import extract_explicit_columns

            explicit_cols, _ = extract_explicit_columns(state.user_request)
            inferred_cols, is_strict = self._infer_columns_from_text(state.user_request)
            if not is_strict and not explicit_cols:
                llm_cols = await self._llm_infer_schema(state)
                if llm_cols:
                    inferred_cols = llm_cols
            state.dataset_profile = DatasetProfile(
                dataset_summary={
                    "rows": 0,
                    "columns": len(inferred_cols),
                    "column_names": inferred_cols,
                    "strict_schema": is_strict,
                },
                table_schema={"tables": {"synthetic": {"columns": inferred_cols}}},
                distributions={},
                correlations={},
            )
            state.analyst_insights = [
                f"No source dataset provided; schema columns={'(strict) ' if is_strict else ''}{', '.join(inferred_cols)}"
            ]
            self.record_log(state, f"Resolved schema ({'strict' if is_strict else 'inferred'}): {inferred_cols}")
            state.next_agent = "requirement"
            return state

        try:
            # Deterministic profiling
            inspect = local_inspect_dataset(state.dataset_path)
            profile = local_profile_dataset(state.dataset_path)
            table_schema = local_infer_schema(state.dataset_path)
            missing = local_analyze_missing_values(state.dataset_path)
            distributions = local_analyze_distributions(state.dataset_path)
            correlations = local_analyze_correlations(state.dataset_path)
            sensitive = local_detect_sensitive_columns(state.dataset_path)
            relationships = local_analyze_relationships(state.dataset_path)

            # Build structured profile
            dataset_profile = DatasetProfile(
                dataset_summary=profile.get("dataset_summary", {}),
                table_schema=table_schema,
                distributions=distributions,
                correlations=correlations,
                quality_issues=profile.get("quality_issues", []),
                sensitive_columns=sensitive.get("sensitive_columns", []),
                relationships=relationships.get("relationships", []),
            )

            # Add dataset_summary columns info
            dataset_profile.dataset_summary.update(
                {
                    "column_names": inspect.get("column_names", []),
                    "dtypes": inspect.get("dtypes", {}),
                }
            )

            # LLM-generated insights backed by the profile
            insights = await self._generate_insights(dataset_profile, inspect, profile, correlations)

            state.dataset_profile = dataset_profile
            state.analyst_insights = insights
            state.next_agent = "requirement"

        except Exception as exc:  # noqa: BLE001
            logger.exception("Data Analyst Agent failed")
            state.error = f"Data Analyst Agent error: {exc}"

        return state

    async def _generate_insights(
        self,
        profile: DatasetProfile,
        inspect: dict,
        full_profile: dict,
        correlations: dict,
    ) -> list[str]:
        """Generate human-readable insights backed by profiling outputs."""
        fallback = [
            f"Dataset has {profile.dataset_summary.get('rows', 0)} rows and {profile.dataset_summary.get('columns', 0)} columns.",
            f"Sensitive columns detected: {', '.join(profile.sensitive_columns) if profile.sensitive_columns else 'none'}.",
            f"Quality issues found: {len(profile.quality_issues)}.",
        ]

        system_prompt = (
            "You are a data analyst. Given a deterministic dataset profile, write 3-5 concise "
            "insights. Every claim must be backed by the actual numbers in the profile. "
            "Do not invent statistics. Mention imbalances, skew, correlations, and PII."
        )
        user_prompt = (
            f"Profile summary: {profile.model_dump(mode='json')}\n"
            f"Inspect: {inspect}\n"
            f"Correlations: {correlations}\n"
            f"Quality issues: {profile.quality_issues}\n"
            f"Sensitive columns: {profile.sensitive_columns}\n"
            "Write insights as a bulleted list."
        )

        try:
            text = await self.ainvoke_text(system_prompt, user_prompt, fallback="\n".join(fallback))
            return [line.strip("- ").strip() for line in text.split("\n") if line.strip()][:5] or fallback
        except Exception:
            return fallback


analyst_agent = DataAnalystAgent()
