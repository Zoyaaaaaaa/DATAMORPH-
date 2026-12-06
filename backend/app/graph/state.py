"""LangGraph state definition for the synthetic data generation workflow."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, Field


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
    semantic_hints: Dict[str, List[str]] = Field(default_factory=dict)
    ambiguities: List[str] = Field(default_factory=list)
    clarification_questions: List[str] = Field(default_factory=list)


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

    # Memory references
    long_term_memory: dict = Field(default_factory=dict)

    def model_dump_for_checkpoint(self) -> dict:
        return self.model_dump(mode="json")


def state_to_dict(state: GraphState) -> dict:
    return state.model_dump(mode="json")


def dict_to_state(data: dict) -> GraphState:
    return GraphState(**data)
