"""Validation API — standalone dataset validation without generation."""

from __future__ import annotations

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, Response, Body

from app.config import settings
from app.api.datasets import _datasets
from app.tools.constraints import validate_synthetic_dataframe, extract_field_constraints, extract_cross_column_rules


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types with nested structure support."""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            if np.isnan(obj):
                return None  # Convert NaN to JSON null
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return [self.default(x) for x in obj]  # Recursively handle array elements
        elif isinstance(obj, bool) and isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)

router = APIRouter(prefix="/validation", tags=["validation"])


def _load_dataset(dataset_id: str) -> pd.DataFrame:
    """Load dataset from disk (CSV or JSON)."""
    if dataset_id not in _datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")

    dataset_info = _datasets[dataset_id]
    file_path = dataset_info["storage_path"]
    file_format = dataset_info.get("file_format", "csv")

    if not Path(file_path).exists():
        raise HTTPException(status_code=404, detail=f"Dataset file not found: {file_path}")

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
        field_constraints[col] = fc_dict

    cross_column_rules = constraints.get("cross_column_rules") or []

    return constraints.get("required_columns", []), field_constraints, cross_column_rules


def _extract_violations(df: pd.DataFrame, required_columns: List[str], field_constraints: Dict[str, Dict[str, Any]], validation_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract specific violations with record IDs."""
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

    # Check for numeric range violations
    for col, fc in field_constraints.items():
        if col not in df.columns:
            continue
        if "min" in fc or "max" in fc:
            min_val = fc.get("min")
            max_val = fc.get("max")
            if min_val is not None:
                bad_mask = df[col] < min_val
                for idx in df[bad_mask].index:
                    record_id = df.loc[idx, id_col]
                    actual_val = df.loc[idx, col]
                    violations.append({
                        "record_id": str(record_id),
                        "field": col,
                        "actual_value": actual_val,
                        "expected": f">={min_val}",
                        "violation_type": "range_violation"
                    })
            if max_val is not None:
                bad_mask = df[col] > max_val
                for idx in df[bad_mask].index:
                    record_id = df.loc[idx, id_col]
                    actual_val = df.loc[idx, col]
                    violations.append({
                        "record_id": str(record_id),
                        "field": col,
                        "actual_value": actual_val,
                        "expected": f"<={max_val}",
                        "violation_type": "range_violation"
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

    return violations


@router.post("/start")
async def start_validation(request: Dict[str, Any]):
    """
    Validate an existing dataset against constraints without generating new data.

    This endpoint performs standalone validation and never invokes the Generation Agent.
    """
    try:
        # Load dataset
        df = _load_dataset(request["dataset_id"])

        # Convert constraints
        required_columns, field_constraints, cross_column_rules = _convert_constraints(request["constraints"])

        # Validate using existing deterministic validation logic
        validation_result = validate_synthetic_dataframe(
            df=df,
            target_rows=None,  # No row count check for validation
            required_columns=required_columns,
            field_constraints=field_constraints,
            cross_column_rules=cross_column_rules,
        )

        # Extract specific violations
        violations = _extract_violations(df, required_columns, field_constraints, validation_result)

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
