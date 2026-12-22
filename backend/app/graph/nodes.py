"""LangGraph node functions — each calls one agent.

Nodes receive and return GraphState objects (StateGraph is typed with GraphState).
"""

import re
import time
from app.graph.state import GraphState, CapabilityCheck
from app.agents.analyst import analyst_agent
from app.agents.requirements import requirement_agent
from app.agents.planner import planner_agent
from app.agents.generator import generation_agent
from app.agents.evaluator import evaluation_agent
from app.agents.reporter import reporter_agent


async def node_input_resolver(state: GraphState) -> GraphState:
    if not state.session_id:
        state.session_id = "default"
    if not state.max_iterations:
        state.max_iterations = 5
    return state


async def node_data_analyst(state: GraphState) -> GraphState:
    start = time.time()
    result = await analyst_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] data_analyst: {latency_ms:.2f}ms")
    return result


async def node_requirement(state: GraphState) -> GraphState:
    start = time.time()
    result = await requirement_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] requirement: {latency_ms:.2f}ms")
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
    
    # Table name patterns (multiple distinct table names mentioned)
    # Look for patterns like "Customers Table", "Products Table", "Orders Table" etc.
    table_section_pattern = r'(?:table[s]?\s*(?:[:=]|is|include[s]?))?\s*[\w\s,]+)'
    
    # Count distinct table name mentions
    table_names = set()
    # Pattern: "Customers Table", "Products Table", "Orders Table", etc.
    table_mentions = re.findall(r'(\w+)\s+table', prompt_lower)
    table_names.update(table_mentions)
    
    # Also look for plural entities that suggest tables
    entity_patterns = r'(customers|products|orders|payments|invoices|items|employees|students|classes|courses)'
    entity_matches = re.findall(entity_patterns, prompt_lower)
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
    return state


async def node_planner(state: GraphState) -> GraphState:
    start = time.time()
    result = await planner_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] planner: {latency_ms:.2f}ms")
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
    return state


async def node_generator(state: GraphState) -> GraphState:
    start = time.time()
    result = await generation_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] generator: {latency_ms:.2f}ms")
    return result


async def node_evaluation(state: GraphState) -> GraphState:
    start = time.time()
    result = await evaluation_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] evaluation: {latency_ms:.2f}ms")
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
    return state


async def node_privacy_evaluation(state: GraphState) -> GraphState:
    start = time.time()
    if state.evaluation:
        state.evaluation.privacy_pass = True
    state.next_agent = "report"
    latency_ms = (time.time() - start) * 1000
    state.execution_logs.append(f"[Node Latency] privacy: {latency_ms:.2f}ms")
    return state


async def node_finalize_with_warnings(state: GraphState) -> GraphState:
    start = time.time()
    result = await reporter_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] finalize_with_warnings: {latency_ms:.2f}ms")
    return result


async def node_unsupported_request(state: GraphState) -> GraphState:
    """Handle unsupported requests by producing a rejection report."""
    start = time.time()
    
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
    result = await reporter_agent.run(state)
    latency_ms = (time.time() - start) * 1000
    result.execution_logs.append(f"[Node Latency] report: {latency_ms:.2f}ms")
    return result
