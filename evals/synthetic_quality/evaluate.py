"""Synthetic data quality evaluation using SDMetrics + Pandera + Scikit-learn.

This runs deterministic statistical fidelity checks independent of the LLM.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sdmetrics.single_table import KSComplement, CATColumns
from pandera import DataFrame, Column, Check, Float, Int, String


def evaluate_quality(real_path: str, synthetic_path: str, metadata: dict | None = None) -> dict:
    """Evaluate synthetic vs real using SDMetrics column-level metrics."""
    real = pd.read_csv(real_path)
    synthetic = pd.read_csv(synthetic_path)

    results = {}
    for col in real.columns:
        if col not in synthetic.columns:
            continue
        if pd.api.types.is_numeric_dtype(real[col]):
            try:
                score = KSComplement().compute(
                    real_data=real[[col]],
                    synthetic_data=synthetic[[col]],
                    metadata=metadata or {},
                    table_name=None,
                    column_names=[col],
                )
                results[col] = {"ks_complement": float(score)}
            except Exception as exc:
                results[col] = {"error": str(exc)}
        else:
            try:
                score = CATColumns().compute(
                    real_data=real[[col]],
                    synthetic_data=synthetic[[col]],
                    metadata=metadata or {},
                    table_name=None,
                    column_names=[col],
                )
                results[col] = {"cat_columns": float(score)}
            except Exception as exc:
                results[col] = {"error": str(exc)}

    return {
        "column_metrics": results,
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
    }


def validate_schema_pandera(df: pd.DataFrame) -> dict:
    """Basic pandera schema validation example."""
    try:
        schema = DataFrame(
            {
                col: Column(
                    Float if pd.api.types.is_numeric_dtype(df[col]) else String,
                    nullable=True,
                )
                for col in df.columns
            }
        )
        schema.validate(df, lazy=True)
        return {"valid": True, "errors": []}
    except Exception as exc:
        return {"valid": False, "errors": [str(exc)]}


if __name__ == "__main__":
    print("Synthetic quality evaluation module ready.")
