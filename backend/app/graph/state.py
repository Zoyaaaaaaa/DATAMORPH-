"""LangGraph state definition for the synthetic data generation workflow."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, Field, model_validator


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    null_count: int = 0
    null_pct: float = 0.0
    unique_count: int = 0
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    median: Optional[float] = None
    skew: Optional[float] = None
    top_values: Dict[str, int] = Field(default_factory=dict)


class DatasetProfile(BaseModel):
    dataset_summary: Dict[str, Any] = Field(default_factory=dict)
    table_schema: Dict[str, Any] = Field(default_factory=dict)
    distributions: Dict[str, Any] = Field(default_factory=dict)
    correlations: Dict[str, Any] = Field(default_factory=dict)
    quality_issues: List[dict] = Field(default_factory=list)
    sensitive_columns: List[str] = Field(default_factory=list)
    relationships: List[dict] = Field(default_factory=list)
    dataset_characteristics: List[str] = Field(default_factory=list)


class GenerationRequirement(BaseModel):
    operation: Literal[
        "generate", "augment", "balance", "edge_cases",
        "change_distribution", "from_scratch", "training", "testing",
        "privacy_preserving",
    ] = "generate"
    target_rows: Optional[int] = None
    target_distribution: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    preserve_relationships: List[List[str]] = Field(default_factory=list)
    purpose: Optional[str] = None
    constraints: List[str] = Field(default_factory=list)
    required_columns: List[str] = Field(default_factory=list)
    field_constraints: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    cross_column_rules: List[Dict[str, str]] = Field(default_factory=list)
    conditional_rules: List[Dict[str, Any]] = Field(default_factory=list)
    paired_constraints: List[Dict[str, Any]] = Field(default_factory=list)
    semantic_hints: Dict[str, List[str]] = Field(default_factory=dict)
    paired_semantic_hints: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    ambiguities: List[str] = Field(default_factory=list)
    clarification_questions: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_field_constraints(self) -> "GenerationRequirement":
        """Validate field constraints for logical consistency.

        Rejects impossible specs such as:
        - min > max for numeric ranges
        - date_min > date_max for date ranges
        - negative target_rows
        """
        for col, fc in self.field_constraints.items():
            # Validate numeric ranges
            if "min" in fc and "max" in fc:
                min_val: Optional[float] = None
                max_val: Optional[float] = None
                try:
                    min_val = float(fc["min"])
                    max_val = float(fc["max"])
                except (ValueError, TypeError):
                    min_val = None
                    max_val = None
                if min_val is not None and max_val is not None and min_val > max_val:
                    raise ValueError(
                        f"Column '{col}': min ({min_val}) cannot be greater than max ({max_val})"
                    )

            # Validate date ranges
            if fc.get("date_min") and fc.get("date_max"):
                from datetime import datetime
                min_date: Optional[datetime] = None
                max_date: Optional[datetime] = None
                try:
                    min_date = datetime.strptime(fc["date_min"], "%Y-%m-%d")
                    max_date = datetime.strptime(fc["date_max"], "%Y-%m-%d")
                except ValueError:
                    min_date = None
                    max_date = None
                if min_date is not None and max_date is not None and min_date > max_date:
                    raise ValueError(
                        f"Column '{col}': date_min ({fc['date_min']}) cannot be after date_max ({fc['date_max']})"
                    )

        # Validate cross-column rules for direct self-contradictions
        seen_pairs: dict[tuple[str, str], str] = {}
        inverse = {">": "<", "<": ">", ">=": "<=", "<=": ">="}
        for rule in self.cross_column_rules:
            left = rule.get("left")
            right = rule.get("right")
            op = rule.get("op")
            if not left or not right or not op:
                continue
            if left == right and op in (">", "<"):
                raise ValueError(f"Impossible cross-column rule: '{left} {op} {right}'")
            if (left, right) in seen_pairs and seen_pairs[(left, right)] == inverse.get(op):
                raise ValueError(f"Contradictory cross-column rules on '{left}' and '{right}'")
            if (right, left) in seen_pairs and seen_pairs[(right, left)] == op:
                raise ValueError(f"Contradictory cross-column rules on '{left}' and '{right}'")
            seen_pairs[(left, right)] = op

        # Validate conditional rules for impossible standalone constraints
        for rule in self.conditional_rules:
            for action in rule.get("then") or []:
                col = action.get("column")
                op = action.get("op")
                val = action.get("value")
                if not col or not op:
                    continue
                fc = self.field_constraints.get(col) or {}
                allowed = fc.get("allowed_values")
                if op == "between" and isinstance(val, (list, tuple)) and len(val) == 2:
                    if float(val[0]) > float(val[1]):
                        raise ValueError(
                            f"Conditional rule on '{col}': min ({val[0]}) cannot be greater than max ({val[1]})"
                        )
                    if "max" in fc and float(val[0]) > float(fc["max"]):
                        raise ValueError(
                            f"Conditional rule on '{col}' min ({val[0]}) exceeds global max ({fc['max']})"
                        )
                    if "min" in fc and float(val[1]) < float(fc["min"]):
                        raise ValueError(
                            f"Conditional rule on '{col}' max ({val[1]}) is below global min ({fc['min']})"
                        )
                elif op in ("<=", "<") and val is not None and "min" in fc:
                    if (op == "<=" and float(val) < float(fc["min"])) or (
                        op == "<" and float(val) <= float(fc["min"])
                    ):
                        raise ValueError(
                            f"Conditional rule on '{col}' ({op} {val}) contradicts global min ({fc['min']})"
                        )
                elif op in (">=", ">") and val is not None and "max" in fc:
                    if (op == ">=" and float(val) > float(fc["max"])) or (
                        op == ">" and float(val) >= float(fc["max"])
                    ):
                        raise ValueError(
                            f"Conditional rule on '{col}' ({op} {val}) contradicts global max ({fc['max']})"
                        )
                elif allowed:
                    allowed_set = {str(a) for a in allowed}
                    if op == "==" and str(val) not in allowed_set:
                        raise ValueError(
                            f"Conditional rule on '{col}' requires '{val}', which is not in allowed values {allowed}"
                        )
                    elif op == "in" and isinstance(val, (list, tuple, set)):
                        if not any(str(v) in allowed_set for v in val):
                            raise ValueError(
                                f"Conditional rule on '{col}' allows {val}, which is disjoint from {allowed}"
                            )
                    elif op == "!=" and allowed_set <= {str(val)}:
                        raise ValueError(
                            f"Conditional rule on '{col}' excludes '{val}', leaving no allowed values"
                        )
                    elif op == "not_in" and isinstance(val, (list, tuple, set)):
                        if not (allowed_set - {str(v) for v in val}):
                            raise ValueError(
                                f"Conditional rule on '{col}' excludes {val}, leaving no allowed values"
                            )

        # Validate target_rows
        if self.target_rows is not None and self.target_rows < 0:
            raise ValueError(f"target_rows ({self.target_rows}) cannot be negative")

        return self


class GenerationPlan(BaseModel):
    generator: str = "HMASynthesizer"
    dataset_type: Literal["single_table", "multi_table"] = "single_table"
    source_tables: List[str] = Field(default_factory=list)
    scale: float = 1.0
    synthesizer_config: Dict[str, Any] = Field(default_factory=dict)
    constraints: List[str] = Field(default_factory=list)
    preserve_relationships: bool = True
    random_seed: int = 42
    output_format: str = "parquet"
    post_generation_actions: List[str] = Field(default_factory=list)
    validated: bool = False


class GenerationResult(BaseModel):
    generation_id: str = ""
    status: str = "pending"
    output_path: Optional[str] = None
    tables: List[str] = Field(default_factory=list)
    row_counts: Dict[str, int] = Field(default_factory=dict)
    error: Optional[str] = None


class EvaluationResult(BaseModel):
    overall_score: Optional[float] = None
    properties: List[dict] = Field(default_factory=list)
    schema_valid: bool = False
    foreign_keys_valid: bool = False
    quality_acceptable: bool = False
    critical_failures: List[str] = Field(default_factory=list)
    target_requirements_met: bool = False
    privacy_pass: bool = False
    privacy_evaluation: Dict[str, Any] = Field(default_factory=dict)
    refinement_suggestions: List[str] = Field(default_factory=list)
    decision: Literal["pass", "refine", "fail", "needs_human_review", "unsupported"] = "pass"


class CapabilityCheck(BaseModel):
    """Result of capability detection."""
    supported: bool = True
    requested_capability: str = "single_table_generation"
    reason: Optional[str] = None
    detected_tables: List[str] = Field(default_factory=list)
    detected_relationships: List[str] = Field(default_factory=list)
    suggested_alternative: Optional[str] = None


class GraphState(BaseModel):
    """Complete workflow state persisted via LangGraph checkpoints."""

    # Session / identity
    session_id: str = ""
    user_id: str = "anonymous"
    thread_id: str = ""

    # Input
    user_request: str = ""
    dataset_path: Optional[str] = None
    dataset_id: Optional[str] = None
    file_format: str = "csv"
    requested_target_rows: Optional[int] = None

    # Data Analyst output
    dataset_profile: Optional[DatasetProfile] = None
    analyst_insights: List[str] = Field(default_factory=list)

    # Requirement Agent output
    requirement: Optional[GenerationRequirement] = None
    clarification_needed: bool = False
    clarification_questions: List[str] = Field(default_factory=list)
    user_clarification_answer: Optional[str] = None
    spec_validation_errors: List[str] = Field(default_factory=list)

    # Capability check output
    capability_check: Optional[CapabilityCheck] = None

    # Planner output
    plan: Optional[GenerationPlan] = None
    plan_validated: bool = False
    approval_required: bool = False
    user_approved: Optional[bool] = None

    # Generation output
    generation: Optional[GenerationResult] = None
    generation_error: Optional[str] = None
    tool_call_count: int = 0

    # Evaluation output
    evaluation: Optional[EvaluationResult] = None
    iteration: int = 0
    max_iterations: int = 5

    # Control flow
    next_agent: str = ""
    routing_decision: Optional[str] = None
    error: Optional[str] = None
    completed: bool = False
    final_report: Optional[dict] = None
    execution_logs: List[str] = Field(default_factory=list)
    nodes_executed: List[str] = Field(default_factory=list)

    # Memory references
    long_term_memory: dict = Field(default_factory=dict)
    refinement_history: List[str] = Field(default_factory=list)

    def model_dump_for_checkpoint(self) -> dict:
        return self.model_dump(mode="json")


def state_to_dict(state: GraphState) -> dict:
    return state.model_dump(mode="json")


def dict_to_state(data: dict) -> GraphState:
    return GraphState(**data)
