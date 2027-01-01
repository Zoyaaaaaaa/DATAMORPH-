"""LangGraph node functions — each calls one agent.

Nodes receive and return GraphState objects (StateGraph is typed with GraphState).
"""

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import settings
from app.graph.state import GraphState, CapabilityCheck
from app.agents.analyst import analyst_agent
from app.agents.requirements import requirement_agent
from app.agents.planner import planner_agent
from app.agents.generator import generation_agent
from app.agents.evaluator import evaluation_agent
from app.agents.reporter import reporter_agent


def _mark_node(state: GraphState, node_name: str) -> None:
    if not state.nodes_executed or state.nodes_executed[-1] != node_name:
        state.nodes_executed.append(node_name)


async def node_input_resolver(state: GraphState) -> GraphState:
    if not state.session_id:
        state.session_id = "default"
    if not state.max_iterations:
        state.max_iterations = 5
    _mark_node(state, "input_resolver")
    return state


async def node_data_analyst(state: GraphState) -> GraphState:
    start = time.time()
    result = await analyst_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] data_analyst: {latency_ms:.2f}ms")
    _mark_node(result, "data_analyst")
    return result


async def node_requirement(state: GraphState) -> GraphState:
    start = time.time()
    result = await requirement_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] requirement: {latency_ms:.2f}ms")
    _mark_node(result, "requirement")
    return result


async def node_capability_check(state: GraphState) -> GraphState:
    """Deterministically detect whether the request requires multi-table generation."""
    start = time.time()
    
    prompt_lower = state.user_request.lower()
    
    # Multi-table detection patterns
    multi_table_indicators = [
        # Explicit multi-table keywords
        r'\bmulti[ -_]table\b',
        r'\brelational\b',
        r'\bforeign[ -_]key\b',
        r'\brelationship\b',
        r'\bjoin\b.*\bon\b',
        r'\bmany[ -_]to[ -_]many\b',
        r'\bone[ -_]to[ -_]many\b',
    ]
    
    # Count distinct table name mentions
    table_names = set()
    # Pattern: "Customers Table", "Products Table", "Orders Table", etc.
    table_mentions = re.findall(r'(\w+)\s+table', prompt_lower)
    table_names.update(table_mentions)

    # Also look for plural entities that suggest tables when structural table cues exist
    entity_patterns = r'\b(customers|products|orders|payments|invoices|items|employees|students|classes|courses|patients|appointments|diagnoses)\b'
    entity_matches = set(re.findall(entity_patterns, prompt_lower))
    has_table_structure = bool(
        re.search(r'\btable\s+\d+\b|\b(?:two|three|four|five|\d+)\s+(?:related\s+)?tables\b', prompt_lower)
        or len(re.findall(r'(?:^|\n)\s*\d+[.)]\s*[A-Za-z_ ]+(?:\(\s*\d+\s*records?\s*\)|table)', prompt_lower)) >= 2
    )
    if has_table_structure:
        table_names.update(entity_matches)
    
    # Look for foreign key relationship language
    fk_indicators = [
        r'foreign\s+key',
        r'references?\s+\w+',
        r'linked\s+to',
        r'belongs\s+to',
        r'parent\s+of',
    ]
    
    # Check for multiple record counts
    record_count_pattern = r'(\d+)\s+records?'
    record_counts = re.findall(record_count_pattern, prompt_lower)
    
    # Determine if multi-table
    is_multi_table = False
    detected_tables = []
    detected_relationships = []
    
    # Check 1: Multiple distinct table names
    if len(table_names) >= 2:
        is_multi_table = True
        detected_tables = list(table_names)
    
    # Check 2: Explicit multi-table keywords
    for pattern in multi_table_indicators:
        if re.search(pattern, prompt_lower):
            is_multi_table = True
            detected_relationships.append(f"Keyword match: {pattern}")
            break
    
    # Check 3: Foreign key language
    for pattern in fk_indicators:
        if re.search(pattern, prompt_lower):
            is_multi_table = True
            detected_relationships.append(f"Foreign key language: {pattern}")
            break
    
    # Check 4: Multiple record counts (suggests multiple tables)
    if len(record_counts) >= 2:
        # Only consider this if we also have other indicators
        if is_multi_table or len(table_names) >= 1:
            is_multi_table = True
            detected_relationships.append(f"Multiple record counts: {record_counts}")
    
    # Build capability check result
    if is_multi_table:
        state.capability_check = CapabilityCheck(
            supported=False,
            requested_capability="multi_table_generation",
            reason="The system currently supports single-table synthetic data generation only. Multi-table relational generation with foreign key relationships is not yet supported.",
            detected_tables=detected_tables,
            detected_relationships=detected_relationships,
            suggested_alternative="For now, please request single-table generation (e.g., 'Generate 10 customer records with columns: customer_id, customer_name, email, phone, registration_date')."
        )
        state.execution_logs.append("[Capability Check] Multi-table generation request detected")
        state.execution_logs.append(f"[Capability Check] Detected tables: {detected_tables}")
        state.execution_logs.append(f"[Capability Check] Decision: UNSUPPORTED")
    else:
        state.capability_check = CapabilityCheck(
            supported=True,
            requested_capability="single_table_generation",
            reason=None,
            detected_tables=[],
            detected_relationships=[],
            suggested_alternative=None
        )
        state.execution_logs.append("[Capability Check] Single-table generation request confirmed")
    
    latency_ms = (time.time() - start) * 1000
    state.execution_logs.append(f"[Node Latency] capability_check: {latency_ms:.2f}ms")
    _mark_node(state, "capability_check")
    return state


async def node_clarification(state: GraphState) -> GraphState:
    """Interrupt point: wait for user clarification answer."""
    start = time.time()
    if state.user_clarification_answer:
        state.user_request += f"\nClarification: {state.user_clarification_answer}"
        state.clarification_needed = False
        state.clarification_questions = []
        state = await requirement_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    state.execution_logs.append(f"[Node Latency] clarification: {latency_ms:.2f}ms")
    _mark_node(state, "clarification")
    return state


async def node_planner(state: GraphState) -> GraphState:
    start = time.time()
    result = await planner_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] planner: {latency_ms:.2f}ms")
    _mark_node(result, "planner")
    return result


async def node_approval(state: GraphState) -> GraphState:
    """Interrupt point: wait for user approval of the plan."""
    start = time.time()
    if state.user_approved is True:
        state.next_agent = "generator"
    elif state.user_approved is False:
        state.next_agent = "planner"
    latency_ms = (time.time() - start) * 1000
    state.execution_logs.append(f"[Node Latency] approval: {latency_ms:.2f}ms")
    _mark_node(state, "approval")
    return state


async def node_generator(state: GraphState) -> GraphState:
    start = time.time()
    result = await generation_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] generator: {latency_ms:.2f}ms")
    _mark_node(result, "generator")
    return result


async def node_evaluation(state: GraphState) -> GraphState:
    start = time.time()
    result = await evaluation_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] evaluation: {latency_ms:.2f}ms")
    _mark_node(result, "evaluation")
    return result


async def node_refinement(state: GraphState) -> GraphState:
    """Refinement: adjust plan and loop back to generator."""
    start = time.time()
    state.iteration += 1
    eval_result = state.evaluation
    if eval_result and eval_result.refinement_suggestions:
        # Store refinement suggestions separately, don't append to user_request
        # This prevents the constraint parser from re-parsing refinement messages
        if not hasattr(state, "refinement_history"):
            state.refinement_history = []
        state.refinement_history.extend(eval_result.refinement_suggestions)
        state.plan = None
        state.plan_validated = False
        state.next_agent = "planner"
    else:
        state.next_agent = "planner"
    latency_ms = (time.time() - start) * 1000
    state.execution_logs.append(f"[Node Latency] refinement: {latency_ms:.2f}ms")
    _mark_node(state, "refinement")
    return state


async def node_privacy_evaluation(state: GraphState) -> GraphState:
    """Block source-record or detected-identifier overlap; report synthetic PII-like fields."""
    from app.tools.profiling import local_detect_sensitive_columns, _read_dataset

    start = time.time()
    pii_detected: list[str] = []
    source_identifier_overlap_columns: list[str] = []
    exact_row_overlap_count = 0
    exact_row_overlap_pct = 0.0
    risk_level = "low"
    privacy_pass = True

    output_path = state.generation.output_path if state.generation else None
    synth_csv = (Path(output_path) / "synthetic.csv") if output_path else None

    if synth_csv and synth_csv.exists():
        pii_info = local_detect_sensitive_columns(str(synth_csv))
        pii_detected = list(pii_info.get("sensitive_columns") or [])
        synth_df = pd.read_csv(synth_csv)

        # Detect extra date-of-birth/zip/city/state/gender quasi-identifiers or email patterns
        pii_name_tokens = ("birth", "dob", "zip", "postal", "mrn", "tax", "ip_")
        for col in synth_df.columns:
            col_l = col.lower()
            if col not in pii_detected and any(t in col_l for t in pii_name_tokens):
                pii_detected.append(col)
            elif col not in pii_detected and synth_df[col].dtype == object:
                sample = synth_df[col].dropna().astype(str).head(25)
                if sample.str.contains(r"@[^@\s]+\.", regex=True).any():
                    pii_detected.append(col)

        # Check exact memorization overlap if source dataset exists
        if state.dataset_path and Path(state.dataset_path).exists():
            real_df = _read_dataset(state.dataset_path)
            common_cols = [c for c in real_df.columns if c in synth_df.columns]
            sensitive_source = set(
                local_detect_sensitive_columns(state.dataset_path).get("sensitive_columns") or []
            )
            for col in common_cols:
                if col not in sensitive_source:
                    continue
                source_values = set(
                    real_df[col].dropna().astype(str).str.strip().str.casefold()
                )
                generated_values = set(
                    synth_df[col].dropna().astype(str).str.strip().str.casefold()
                )
                if source_values.intersection(generated_values):
                    source_identifier_overlap_columns.append(col)

            if common_cols and len(synth_df) > 0:
                real_hashes = pd.util.hash_pandas_object(
                    real_df[common_cols].fillna("").astype(str),
                    index=False,
                ).to_numpy(dtype=np.uint64)
                synthetic_hashes = pd.util.hash_pandas_object(
                    synth_df[common_cols].fillna("").astype(str),
                    index=False,
                ).to_numpy(dtype=np.uint64)
                exact_row_overlap_count = int(
                    np.isin(synthetic_hashes, np.unique(real_hashes)).sum()
                )
                exact_row_overlap_pct = round(
                    exact_row_overlap_count / len(synth_df) * 100.0,
                    2,
                )

            if source_identifier_overlap_columns or exact_row_overlap_count:
                risk_level = "high"
                privacy_pass = False
            elif pii_detected:
                risk_level = "medium"

    privacy_report = {
        "privacy_pass": privacy_pass,
        "pii_detected": pii_detected,
        "pii_count": len(pii_detected),
        "source_identifier_overlap_columns": source_identifier_overlap_columns,
        "risk_level": risk_level,
        "source_dataset_provided": bool(state.dataset_path),
        "synthetic_only_no_real_pii": not bool(state.dataset_path),
        "exact_row_overlap_pct": exact_row_overlap_pct,
        "exact_row_overlap_count": exact_row_overlap_count,
        "method": "heuristic_pii_scan_and_source_overlap_block",
        "warnings": (
            ["PII-like fields were detected; this scan does not prove that data is anonymous."]
            if pii_detected and privacy_pass
            else []
        ),
    }

    if state.evaluation:
        state.evaluation.privacy_pass = privacy_pass
        state.evaluation.privacy_evaluation = privacy_report
        if not privacy_pass:
            message = (
                "Privacy policy blocked output because generated records overlap "
                "source identifiers or exact source rows."
            )
            state.evaluation.quality_acceptable = False
            state.evaluation.decision = "fail"
            if message not in state.evaluation.critical_failures:
                state.evaluation.critical_failures.append(message)

            if state.generation:
                output_dir = Path(state.generation.output_path or "").resolve()
                storage_root = settings.SYNTHETIC_DATA_DIR.resolve()
                if storage_root in output_dir.parents:
                    for filename in ("synthetic.csv", "synthetic.json", "generation_spec.json"):
                        candidate = output_dir / filename
                        try:
                            candidate.unlink()
                        except FileNotFoundError:
                            pass
                state.generation.status = "failed"
                state.generation.output_path = None
                state.generation.error = message
            state.generation_error = message

    state.execution_logs.append(
        f"[Privacy Evaluation] pii_detected={pii_detected}, "
        f"source_identifier_overlap_columns={source_identifier_overlap_columns}, "
        f"exact_row_overlap_count={exact_row_overlap_count}, risk_level={risk_level}, "
        f"privacy_pass={privacy_pass}"
    )
    state.next_agent = "report"
    latency_ms = (time.time() - start) * 1000
    state.execution_logs.append(f"[Node Latency] privacy: {latency_ms:.2f}ms")
    _mark_node(state, "privacy")
    return state


async def node_finalize_with_warnings(state: GraphState) -> GraphState:
    start = time.time()
    _mark_node(state, "finalize_with_warnings")
    result = await reporter_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] finalize_with_warnings: {latency_ms:.2f}ms")
    return result


async def node_unsupported_request(state: GraphState) -> GraphState:
    """Handle unsupported requests by producing a rejection report."""
    start = time.time()
    _mark_node(state, "unsupported_request")

    cap_check = state.capability_check
    if cap_check and not cap_check.supported:
        # Build final report for unsupported request
        state.final_report = {
            "decision": "UNSUPPORTED",
            "quality_score": 0.0,
            "reason": cap_check.reason,
            "requested_capability": cap_check.requested_capability,
            "detected_tables": cap_check.detected_tables,
            "detected_relationships": cap_check.detected_relationships,
            "suggested_alternative": cap_check.suggested_alternative,
            "supported_capabilities": ["single_table_generation"],
            "unsupported_capabilities": ["multi_table_generation", "foreign_key_relationships", "referential_integrity"],
            "nodes_executed": list(state.nodes_executed),
        }
        state.execution_logs.append("[Unsupported Request] Generation skipped - capability not supported")
        state.execution_logs.append(f"[Unsupported Request] Requested: {cap_check.requested_capability}")
        state.execution_logs.append(f"[Unsupported Request] Reason: {cap_check.reason}")
        state.completed = True
    else:
        # Should not reach here, but handle gracefully
        state.execution_logs.append("[Unsupported Request] Unexpected: capability check passed but routed here")
        state.completed = True

    latency_ms = (time.time() - start) * 1000
    state.execution_logs.append(f"[Node Latency] unsupported_request: {latency_ms:.2f}ms")
    return state


async def node_report(state: GraphState) -> GraphState:
    start = time.time()
    _mark_node(state, "report")
    result = await reporter_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] report: {latency_ms:.2f}ms")
    return result
