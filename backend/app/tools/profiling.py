"""Deterministic local profiling and inspection tools.

These run inside the orchestrator process (not via MCP) and produce
structured profiles that the Data Analyst Agent interprets.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pandas as pd


def _read_dataset(path: str) -> pd.DataFrame:
    ext = path.lower().rsplit(".", 1)[-1] if "." in path else "csv"
    if ext in ("xlsx", "xls"):
        return pd.read_excel(path)
    if ext == "json":
        try:
            return pd.read_json(path)
        except Exception:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return pd.DataFrame(data)
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict):
                        return pd.DataFrame(v)
                return pd.DataFrame([data])
    return pd.read_csv(path)


def local_inspect_dataset(path: str) -> dict:
    """Return structure: tables, columns, sizes, dtypes, and sample rows."""
    df = _read_dataset(path)
    sample = df.head(10).replace({float("nan"): None}).to_dict(orient="records")
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3),
        "sample": sample,
    }


def local_profile_dataset(path: str) -> dict:
    """Full statistical + quality profile."""
    df = _read_dataset(path)
    profile: Dict[str, Any] = {
        "dataset_summary": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
        },
        "columns": {},
        "quality_issues": [],
    }

    for col in df.columns:
        series = df[col]
        col_profile: Dict[str, Any] = {
            "dtype": str(series.dtype),
            "non_null_count": int(series.count()),
            "null_count": int(series.isna().sum()),
            "null_pct": round(float(series.isna().mean() * 100), 2),
            "unique_count": int(series.nunique()),
        }

        if pd.api.types.is_numeric_dtype(series):
            col_profile.update(
                {
                    "mean": float(series.mean()) if series.count() else None,
                    "std": float(series.std()) if series.count() else None,
                    "min": float(series.min()) if series.count() else None,
                    "max": float(series.max()) if series.count() else None,
                    "median": float(series.median()) if series.count() else None,
                    "skew": float(series.skew()) if series.count() else None,
                }
            )
        else:
            top = series.value_counts(dropna=True).head(5)
            col_profile.update(
                {
                    "top_values": {str(k): int(v) for k, v in top.items()},
                }
            )
        profile["columns"][col] = col_profile

    # Quality issues
    for col in df.columns:
        null_pct = float(df[col].isna().mean() * 100)
        if null_pct > 50:
            profile["quality_issues"].append(
                {"column": col, "issue": "high_null_percentage", "value": round(null_pct, 2)}
            )
        if df[col].duplicated().any() and df[col].nunique() == 1:
            profile["quality_issues"].append(
                {"column": col, "issue": "constant_column"}
            )

    return profile


def local_infer_schema(path: str) -> dict:
    """Infer a Pandera/SDV-style schema from the dataset."""
    df = _read_dataset(path)
    columns = {}
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_integer_dtype(series):
            sdtype = "numerical"
        elif pd.api.types.is_float_dtype(series):
            sdtype = "numerical"
        elif pd.api.types.is_bool_dtype(series):
            sdtype = "categorical"
        elif pd.api.types.is_datetime64_any_dtype(series):
            sdtype = "datetime"
        else:
            sdtype = "categorical"
        columns[col] = {"sdtype": sdtype, "pii": False}
    return {"columns": columns, "primary_keys": [], "relationships": []}


def local_analyze_missing_values(path: str) -> dict:
    df = _read_dataset(path)
    missing = df.isna().sum()
    return {
        "total_missing": int(missing.sum()),
        "columns_with_missing": {
            str(k): int(v) for k, v in missing[missing > 0].items()
        },
        "missing_pct_by_column": {
            str(k): round(float(v / len(df) * 100), 2)
            for k, v in (df.isna().mean()).items()
            if v > 0
        },
    }


def local_analyze_distributions(path: str) -> dict:
    df = _read_dataset(path)
    result: Dict[str, Any] = {}
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            result[col] = {
                "type": "numeric",
                "histogram": series.describe().to_dict(),
                "skew": float(series.skew()) if series.count() else None,
                "kurtosis": float(series.kurtosis()) if series.count() else None,
            }
        else:
            vc = series.value_counts(dropna=True)
            result[col] = {
                "type": "categorical",
                "unique": int(series.nunique()),
                "top": {str(k): int(v) for k, v in vc.head(10).items()},
            }
    return result


def local_analyze_correlations(path: str) -> dict:
    df = _read_dataset(path)
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return {"correlations": {}, "note": "fewer than 2 numeric columns"}
    corr = numeric_df.corr()
    return {
        "correlation_matrix": {
            str(k): {str(kk): float(vv) for kk, vv in v.items()}
            for k, v in corr.items()
            for kk in [k]
        },
        "strong_correlations": _strong_correlations(corr),
    }


def _strong_correlations(corr: pd.DataFrame, threshold: float = 0.6) -> List[dict]:
    found: List[dict] = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if abs(val) >= threshold:
                found.append(
                    {
                        "col1": str(cols[i]),
                        "col2": str(cols[j]),
                        "correlation": round(val, 3),
                    }
                )
    return found


def local_detect_sensitive_columns(path: str) -> dict:
    """Heuristic PII detection based on column names."""
    df = _read_dataset(path)
    sensitive_keywords = [
        "email", "ssn", "social", "credit_card", "card", "address",
        "phone", "phone_number", "name", "first_name", "last_name",
        "billing", "passport", "license",
    ]
    sensitive: List[str] = []
    for col in df.columns:
        c = col.lower()
        if any(kw in c for kw in sensitive_keywords):
            sensitive.append(col)
    return {"sensitive_columns": sensitive, "count": len(sensitive)}


def local_analyze_relationships(path: str) -> dict:
    """Detect likely foreign-key / relationship candidates by column name matching."""
    df = _read_dataset(path)
    relationships: List[dict] = []
    cols = list(df.columns)
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1 :]:
            if c1.lower() == c2.lower() or c1.lower().replace("_id", "") == c2.lower().replace("_id", ""):
                relationships.append(
                    {
                        "table1_column": c1,
                        "table2_column": c2,
                        "type": "candidate_foreign_key",
                    }
                )
    return {"relationships": relationships}


def local_validate_schema(df: pd.DataFrame, schema: dict) -> dict:
    """Validate a dataframe against a declared schema (columns + dtypes)."""
    errors: List[str] = []
    declared = schema.get("columns", {})
    for col, spec in declared.items():
        if col not in df.columns:
            errors.append(f"Missing column: {col}")
            continue
        expected = spec.get("sdtype")
        if expected == "numerical" and not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Column {col} expected numerical, got {df[col].dtype}")
        if expected == "datetime" and not pd.api.types.is_datetime64_any_dtype(df[col]):
            errors.append(f"Column {col} expected datetime, got {df[col].dtype}")
    return {"valid": len(errors) == 0, "errors": errors}


def local_validate_foreign_keys(
    child_df: pd.DataFrame, parent_df: pd.DataFrame, fk_column: str, pk_column: str
) -> dict:
    """Validate that every non-null child FK value exists in parent PK."""
    if fk_column not in child_df.columns or pk_column not in parent_df.columns:
        return {"valid": False, "error": "column not found"}
    child_values = set(child_df[fk_column].dropna().unique())
    parent_values = set(parent_df[pk_column].unique())
    orphans = child_values - parent_values
    return {
        "valid": len(orphans) == 0,
        "orphan_count": len(orphans),
        "orphans": list(orphans)[:20],
    }
