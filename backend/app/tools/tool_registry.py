"""Tool registry: agent-to-tool permission mapping.

Agents only receive the tools they are authorised to use. This prevents
unrestricted tool access and enforces the supervisor-driven architecture.
"""

from typing import Dict, List, Set

# MCP tools exposed by the SDV server (and extended server)
MCP_TOOL_SDV_GENERATE = "sdv_generate"
MCP_TOOL_SDV_EVALUATE = "sdv_evaluate"
MCP_TOOL_SDV_VISUALIZE = "sdv_visualize"
MCP_TOOL_INSPECT_DATASET = "inspect_dataset"
MCP_TOOL_PROFILE_DATASET = "profile_dataset"
MCP_TOOL_INFER_METADATA = "infer_metadata"
MCP_TOOL_VALIDATE_METADATA = "validate_metadata"
MCP_TOOL_PREVIEW_GENERATION = "preview_generation"
MCP_TOOL_SDV_GENERATE_WITH_CONFIG = "sdv_generate_with_config"
MCP_TOOL_VALIDATE_SYNTHETIC_DATA = "validate_synthetic_data"
MCP_TOOL_GET_GENERATION_STATUS = "get_generation_status"

# Local (non-MCP) deterministic tools
LOCAL_TOOL_INSPECT_DATASET = "local_inspect_dataset"
LOCAL_TOOL_PROFILE_DATASET = "local_profile_dataset"
LOCAL_TOOL_INFER_SCHEMA = "local_infer_schema"
LOCAL_TOOL_ANALYZE_MISSING = "local_analyze_missing_values"
LOCAL_TOOL_ANALYZE_DISTRIBUTIONS = "local_analyze_distributions"
LOCAL_TOOL_ANALYZE_CORRELATIONS = "local_analyze_correlations"
LOCAL_TOOL_DETECT_SENSITIVE = "local_detect_sensitive_columns"
LOCAL_TOOL_ANALYZE_RELATIONSHIPS = "local_analyze_relationships"
LOCAL_TOOL_VALIDATE_SCHEMA = "local_validate_schema"
LOCAL_TOOL_VALIDATE_FOREIGN_KEYS = "local_validate_foreign_keys"

# Agent -> allowed tool names (mixed MCP + local)
AGENT_TOOL_PERMISSIONS: Dict[str, Set[str]] = {
    "data_analyst": {
        LOCAL_TOOL_INSPECT_DATASET,
        LOCAL_TOOL_PROFILE_DATASET,
        LOCAL_TOOL_INFER_SCHEMA,
        LOCAL_TOOL_ANALYZE_MISSING,
        LOCAL_TOOL_ANALYZE_DISTRIBUTIONS,
        LOCAL_TOOL_ANALYZE_CORRELATIONS,
        LOCAL_TOOL_DETECT_SENSITIVE,
        LOCAL_TOOL_ANALYZE_RELATIONSHIPS,
        MCP_TOOL_INSPECT_DATASET,
        MCP_TOOL_PROFILE_DATASET,
        MCP_TOOL_INFER_METADATA,
        MCP_TOOL_VALIDATE_METADATA,
    },
    "requirement": set(),  # No dataset-writing tools; conversational only
    "planner": {
        MCP_TOOL_INSPECT_DATASET,
        MCP_TOOL_INFER_METADATA,
        MCP_TOOL_VALIDATE_METADATA,
        MCP_TOOL_PREVIEW_GENERATION,
        LOCAL_TOOL_INSPECT_DATASET,
        LOCAL_TOOL_INFER_SCHEMA,
    },
    "generator": {
        MCP_TOOL_SDV_GENERATE,
        MCP_TOOL_SDV_GENERATE_WITH_CONFIG,
        MCP_TOOL_PREVIEW_GENERATION,
        LOCAL_TOOL_VALIDATE_SCHEMA,
        LOCAL_TOOL_VALIDATE_FOREIGN_KEYS,
    },
    "evaluator": {
        MCP_TOOL_SDV_EVALUATE,
        MCP_TOOL_SDV_VISUALIZE,
        MCP_TOOL_VALIDATE_SYNTHETIC_DATA,
        MCP_TOOL_GET_GENERATION_STATUS,
        LOCAL_TOOL_VALIDATE_SCHEMA,
    },
    "reporter": {
        MCP_TOOL_GET_GENERATION_STATUS,
        MCP_TOOL_SDV_EVALUATE,
        LOCAL_TOOL_VALIDATE_SCHEMA,
    },
}


def get_tools_for_agent(agent_name: str) -> Set[str]:
    """Return the set of tool names an agent is allowed to use."""
    return set(AGENT_TOOL_PERMISSIONS.get(agent_name, set()))


def is_tool_allowed(agent_name: str, tool_name: str) -> bool:
    return tool_name in AGENT_TOOL_PERMISSIONS.get(agent_name, set())
