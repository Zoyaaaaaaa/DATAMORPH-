"""Validation API — standalone dataset validation without generation."""

from __future__ import annotations

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from app.api.datasets import get_owned_dataset
from app.security import require_api_token
from app.tools.constraints import validate_synthetic_dataframe


class ValidationRequest(BaseModel):
    dataset_id: str
    constraints: Dict[str, Any]

router = APIRouter(prefix="/validation", tags=["validation"])


def _load_dataset(dataset_id: str, owner_id: str) -> pd.DataFrame:
    """Load dataset from disk (CSV or JSON)."""
    dataset_info = get_owned_dataset(dataset_id, owner_id)
    file_path = dataset_info["storage_path"]
    file_format = dataset_info.get("file_format", "csv")

    if not Path(file_path).exists():
        raise HTTPException(status_code=404, detail="Dataset file not found")

    if file_format == "csv":
        df = pd.read_csv(file_path)
    elif file_format == "json":
        df = pd.read_json(file_path)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {file_format}")

    # Convert to dict and back to ensure Python types
    df = pd.DataFrame(df.to_dict(orient='records'))

    return df


def _convert_constraints(constraints: Dict[str, Any]) -> tuple:
    """Convert constraints dict to internal format."""
    field_constraints = {}
    for col, fc in constraints.get("field_constraints", {}).items():
        fc_dict = {}
        if fc.get("min") is not None:
            fc_dict["min"] = fc["min"]
        if fc.get("max") is not None:
            fc_dict["max"] = fc["max"]
        if fc.get("allowed_values"):
            fc_dict["allowed_values"] = fc["allowed_values"]
        if fc.get("non_null"):
            fc_dict["non_null"] = True
        if fc.get("unique"):
            fc_dict["unique"] = True
        if fc.get("date_min"):
            fc_dict["date_min"] = fc["date_min"]
        if fc.get("date_max"):
            fc_dict["date_max"] = fc["date_max"]
        if fc.get("id_regex"):
            fc_dict["id_regex"] = fc["id_regex"]
        if fc.get("pattern"):
            fc_dict["pattern"] = fc["pattern"]
        if fc.get("format_type"):
            fc_dict["format_type"] = fc["format_type"]
        if fc.get("digit_length") is not None:
            fc_dict["digit_length"] = fc["digit_length"]
        if fc.get("alpha_length") is not None:
            fc_dict["alpha_length"] = fc["alpha_length"]
        field_constraints[col] = fc_dict

    cross_column_rules = constraints.get("cross_column_rules") or []
    conditional_rules = constraints.get("conditional_rules") or []

    return constraints.get("required_columns", []), field_constraints, cross_column_rules, conditional_rules


def _extract_violations(
    df: pd.DataFrame,
    required_columns: List[str],
    field_constraints: Dict[str, Dict[str, Any]],
    validation_result: Dict[str, Any],
    cross_column_rules: Optional[List[Dict[str, str]]] = None,
    conditional_rules: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Extract specific violations with record IDs."""
    import re
    from app.tools.constraints import _format_cell_for_pattern

    violations = []

    # Get the ID column for record identification
    id_col = None
    for col in df.columns:
        if "id" in col.lower():
            id_col = col
            break

    if id_col is None:
        id_col = df.columns[0]  # Use first column as fallback

    # Check for null values
    for col, fc in field_constraints.items():
        if col not in df.columns:
            continue
        if fc.get("non_null"):
            null_mask = df[col].isna()
            if null_mask.any():
                for idx in df[null_mask].index:
                    record_id = df.loc[idx, id_col]
                    violations.append({
                        "record_id": str(record_id),
                        "field": col,
                        "actual_value": "null",
                        "expected": "non-null",
                        "violation_type": "null_value"
                    })

    # Check for unique constraint
    for col, fc in field_constraints.items():
        if col not in df.columns:
            continue
        if fc.get("unique"):
            duplicates = df[df[col].duplicated(keep=False)]
            for idx in duplicates.index:
                record_id = df.loc[idx, id_col]
                actual_val = df.loc[idx, col]
                violations.append({
                    "record_id": str(record_id),
                    "field": col,
                    "actual_value": actual_val,
                    "expected": "unique",
                    "violation_type": "duplicate"
                })

    # Check for numeric range violations (skip when date_min/date_max handles dates)
    for col, fc in field_constraints.items():
        if col not in df.columns:
            continue
        if ("date_min" in fc or "date_max" in fc):
            parsed_dates = pd.to_datetime(df[col], errors="coerce")
            bad_date = parsed_dates.isna()
            if fc.get("date_min"):
                bad_date |= parsed_dates < pd.to_datetime(fc["date_min"])
            if fc.get("date_max"):
                bad_date |= parsed_dates > pd.to_datetime(fc["date_max"])
            for idx in df[bad_date].index:
                record_id = df.loc[idx, id_col]
                violations.append({
                    "record_id": str(record_id),
                    "field": col,
                    "actual_value": df.loc[idx, col],
                    "expected": f"date between {fc.get('date_min')} and {fc.get('date_max')}",
                    "violation_type": "date_range_violation",
                })
        elif "min" in fc or "max" in fc:
            min_val = fc.get("min")
            max_val = fc.get("max")
            numeric_values = pd.to_numeric(df[col], errors="coerce")
            bad_range = numeric_values.isna()
            if min_val is not None:
                bad_range |= numeric_values < min_val
            if max_val is not None:
                bad_range |= numeric_values > max_val
            for idx in df[bad_range].index:
                record_id = df.loc[idx, id_col]
                violations.append({
                    "record_id": str(record_id),
                    "field": col,
                    "actual_value": df.loc[idx, col],
                    "expected": f"between {min_val} and {max_val}",
                    "violation_type": "range_violation",
                })

        regex_str = fc.get("id_regex") or fc.get("pattern")
        if regex_str:
            pat = re.compile(regex_str)
            for idx in df.index:
                cell_str = _format_cell_for_pattern(df.loc[idx, col])
                if cell_str and not pat.match(cell_str):
                    violations.append({
                        "record_id": str(df.loc[idx, id_col]),
                        "field": col,
                        "actual_value": df.loc[idx, col],
                        "expected": f"pattern {regex_str}",
                        "violation_type": "format_violation",
                    })

    # Check for allowed values violations
    for col, fc in field_constraints.items():
        if col not in df.columns:
            continue
        if fc.get("allowed_values"):
            allowed = set(fc["allowed_values"])
            bad_mask = ~df[col].isin(allowed)
            for idx in df[bad_mask].index:
                record_id = df.loc[idx, id_col]
                actual_val = df.loc[idx, col]
                violations.append({
                    "record_id": str(record_id),
                    "field": col,
                    "actual_value": actual_val,
                    "expected": f"one of {sorted(allowed)}",
                    "violation_type": "invalid_value"
                })

        # Check cross-column comparison rules
    for rule in (cross_column_rules or []):
        left_col = rule.get("left")
        right_col = rule.get("right")
        op = rule.get("op", ">")
        if not left_col or not right_col or left_col not in df.columns or right_col not in df.columns:
            continue
        l_dt = pd.to_datetime(df[left_col], errors="coerce")
        r_dt = pd.to_datetime(df[right_col], errors="coerce")
        if not l_dt.isna().any() and not r_dt.isna().any():
            l_cmp, r_cmp = l_dt, r_dt
        else:
            l_cmp = pd.to_numeric(df[left_col], errors="coerce")
            r_cmp = pd.to_numeric(df[right_col], errors="coerce")
        if l_cmp.isna().any() or r_cmp.isna().any():
            bad_mask = pd.Series(True, index=df.index)
        elif op == ">":
            bad_mask = ~(l_cmp > r_cmp)
        elif op == "<":
            bad_mask = ~(l_cmp < r_cmp)
        elif op == ">=":
            bad_mask = ~(l_cmp >= r_cmp)
        elif op == "<=":
            bad_mask = ~(l_cmp <= r_cmp)
        else:
            bad_mask = pd.Series(False, index=df.index)
        for idx in df[bad_mask].index:
            violations.append({
                "record_id": str(df.loc[idx, id_col]),
                "field": left_col,
                "actual_value": df.loc[idx, left_col],
                "expected": f"{left_col} {op} {right_col} ({df.loc[idx, right_col]})",
                "violation_type": "cross_column_violation",
            })

    # Check for conditional rules violations
    if conditional_rules:
        from app.tools.constraints import evaluate_scalar_predicate

        for rule in conditional_rules:
            when_preds = rule.get("when") or []
            then_preds = rule.get("then") or []
            if not when_preds or not then_preds:
                continue
            needed_cols = [p.get("column") for p in (*when_preds, *then_preds) if p.get("column")]
            if not all(c in df.columns for c in needed_cols):
                continue
            for idx in df.index:
                when_ok = all(evaluate_scalar_predicate(df.loc[idx, p["column"]], p) for p in when_preds)
                if not when_ok:
                    continue
                for tp in then_preds:
                    t_col = tp["column"]
                    if not evaluate_scalar_predicate(df.loc[idx, t_col], tp):
                        record_id = df.loc[idx, id_col]
                        violations.append({
                            "record_id": str(record_id),
                            "field": t_col,
                            "actual_value": df.loc[idx, t_col],
                            "expected": f"{tp.get('op')} {tp.get('value')} when {when_preds}",
                            "violation_type": "conditional_rule_violation",
                        })

    return violations


@router.post("/start")
async def start_validation(
    payload: ValidationRequest,
    owner_id: str = Depends(require_api_token),
):
    """
    Validate an existing dataset against constraints without generating new data.

    This endpoint performs standalone validation and never invokes the Generation Agent.
    """
    try:
        # Load dataset
        df = _load_dataset(payload.dataset_id, owner_id)

        # Convert constraints
        required_columns, field_constraints, cross_column_rules, conditional_rules = _convert_constraints(
            payload.constraints
        )

        # Validate using existing deterministic validation logic
        validation_result = validate_synthetic_dataframe(
            df=df,
            target_rows=None,  # No row count check for validation
            required_columns=required_columns,
            field_constraints=field_constraints,
            cross_column_rules=cross_column_rules,
            conditional_rules=conditional_rules,
        )

        # Extract specific violations
        violations = _extract_violations(
            df,
            required_columns,
            field_constraints,
            validation_result,
            cross_column_rules=cross_column_rules,
            conditional_rules=conditional_rules,
        )

        # Calculate statistics
        total_records = len(df)
        invalid_record_ids = set(v["record_id"] for v in violations)
        invalid_records = len(invalid_record_ids)
        valid_records = total_records - invalid_records

        # Determine decision
        decision = "PASS" if validation_result["passed"] else "REJECT"

        # Convert entire response to Python types to avoid numpy serialization issues
        def convert_all(obj):
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                if np.isnan(obj):
                    return None  # Convert NaN to JSON null
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return [convert_all(x) for x in obj]
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, dict):
                return {k: convert_all(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_all(v) for v in obj]
            return obj

        response_data = convert_all({
            "decision": decision,
            "total_records": total_records,
            "valid_records": valid_records,
            "invalid_records": invalid_records,
            "violations": violations,
            "score": validation_result["score"],
            "checks_passed": sum(1 for c in validation_result["checks"] if c["passed"]),
            "checks_total": len(validation_result["checks"]),
            "details": {
                "critical_failures": validation_result["critical_failures"],
                "checks": validation_result["checks"],
            },
        })

        return Response(
            content=json.dumps(response_data),
            media_type="application/json"
        )

    except HTTPException:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))
