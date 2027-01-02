"""Generation Agent — drives data synthesis using SDV / Statistical Copula and manages artifact outputs."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from app.agents.base import BaseAgent
from app.graph.state import GraphState, GenerationPlan, GenerationResult
from app.config import settings

logger = logging.getLogger(__name__)


class GenerationAgent(BaseAgent):
    """Executes synthetic data generation according to the approved plan."""

    def __init__(self) -> None:
        super().__init__("Generation Agent", temperature=0.1)

    async def run(self, state: GraphState) -> GraphState:
        self.record_log(state, "Starting synthetic data generation")

        plan = state.plan or GenerationPlan()
        requirement = state.requirement

        target_rows = (
            requirement.target_rows
            if requirement and requirement.target_rows is not None
            else 25
        )

        generation_id = str(uuid.uuid4())

        try:
            if not 1 <= target_rows <= settings.MAX_GENERATION_ROWS:
                raise ValueError(
                    f"Generation target must be between 1 and "
                    f"{settings.MAX_GENERATION_ROWS:,} rows."
                )

            output_dir = settings.SYNTHETIC_DATA_DIR / (state.thread_id or generation_id)
            output_dir.mkdir(parents=True, exist_ok=True)
            if state.dataset_path and Path(state.dataset_path).exists():
                self.record_log(state, f"Synthesizing {target_rows} rows from dataset: {state.dataset_path}")
                gen_result = await asyncio.to_thread(
                    self._local_generate,
                    state.dataset_path,
                    plan,
                    target_rows,
                    output_dir,
                    state,
                )
            else:
                self.record_log(state, "No source dataset on disk; generating pure synthetic data from prompt requirements")
                cols = []
                if requirement and requirement.required_columns:
                    cols = list(requirement.required_columns)
                elif state.dataset_profile and state.dataset_profile.table_schema:
                    tables = state.dataset_profile.table_schema.get("tables", {})
                    if "synthetic" in tables:
                        cols = tables["synthetic"].get("columns", [])
                if not cols:
                    cols = ["customer_id", "age", "city", "tier", "monthly_spend_inr", "churned"]

                field_constraints = requirement.field_constraints if requirement else {}
                cross_rules = requirement.cross_column_rules if requirement else []
                conditional_rules = requirement.conditional_rules if requirement else []
                paired_constraints = requirement.paired_constraints if requirement else []
                semantic_hints = requirement.semantic_hints if requirement else {}
                paired_semantic_hints = requirement.paired_semantic_hints if requirement else {}

                # Use chunked generation with all-or-nothing validation in a worker thread
                self.record_log(
                    state,
                    f"Executing chunked deterministic generator for "
                    f"{target_rows} rows, cols={cols}",
                )
                synthetic_df, chunk_logs, failure_reason = await asyncio.to_thread(
                    self._generate_chunked_with_validation,
                    state.user_request,
                    target_rows,
                    plan.random_seed or 42,
                    cols,
                    field_constraints,
                    cross_rules,
                    paired_constraints,
                    semantic_hints,
                    conditional_rules,
                    paired_semantic_hints,
                )
                for entry in chunk_logs:
                    self.record_log(state, entry)

                if synthetic_df is None:
                    for stale in ("synthetic.csv", "synthetic.json"):
                        p = output_dir / stale
                        if p.exists():
                            p.unlink()
                    raise ValueError(failure_reason or "Chunked validation failed; no data published")

                out_csv = output_dir / "synthetic.csv"
                out_json = output_dir / "synthetic.json"
                out_spec = output_dir / "generation_spec.json"

                def _write_outputs() -> None:
                    synthetic_df.to_csv(out_csv, index=False)
                    synthetic_df.to_json(
                        out_json,
                        orient="records",
                        indent=2 if len(synthetic_df) <= 50_000 else None,
                    )
                    spec_metadata = {
                        "generation_id": generation_id,
                        "random_seed": plan.random_seed or 42,
                        "target_rows": target_rows,
                        "columns": cols,
                        "field_constraints": field_constraints,
                        "cross_column_rules": cross_rules,
                        "conditional_rules": conditional_rules,
                        "paired_constraints": paired_constraints,
                        "semantic_hints": semantic_hints,
                    }
                    with open(out_spec, "w", encoding="utf-8") as f:
                        json.dump(spec_metadata, f, indent=2, default=str)

                await asyncio.to_thread(_write_outputs)

                gen_result = GenerationResult(
                    generation_id=generation_id,
                    status="completed",
                    output_path=str(output_dir),
                    tables=["synthetic"],
                    row_counts={"synthetic": int(len(synthetic_df))},
                )

            self.record_log(state, f"Generation finished: rows={gen_result.row_counts}, path={gen_result.output_path}")
            state.generation = gen_result
            state.next_agent = "evaluation"

        except Exception as exc:
            logger.exception("Generation Agent failed")
            state.generation_error = str(exc)
            state.generation = GenerationResult(
                generation_id=generation_id,
                status="failed",
                error=str(exc),
            )
            state.next_agent = "evaluation"

        return state

    @staticmethod
    def _local_generate(
        dataset_path: str,
        plan: GenerationPlan,
        target_rows: int,
        output_dir: Path,
        state: GraphState,
    ) -> GenerationResult:
        """Deterministic multivariate synthetic generation using statistical copula and distributions."""
        p = Path(dataset_path)
        if p.suffix.lower() == ".json":
            df = pd.read_json(p)
        else:
            df = pd.read_csv(p)

        n_source = len(df)
        if n_source == 0:
            raise ValueError("Source dataset is empty")

        rng = np.random.default_rng(plan.random_seed or 42)
        indices = rng.choice(n_source, size=target_rows, replace=True)
        synthetic = df.iloc[indices].copy().reset_index(drop=True)

        req_lower = (state.user_request or "").lower()

        # Balance classes if requested (binary and multi-class target columns)
        if (state.requirement and state.requirement.operation == "balance") or "balanc" in req_lower:
            target_cols: list[str] = []
            # Prefer columns explicitly named near 'balanc' or in prompt
            for col in synthetic.columns:
                col_l = col.lower()
                if "id" in col_l:
                    continue
                if re.search(rf"\b(?:{re.escape(col_l)}|{re.escape(col_l.replace('_', ' '))})\b", req_lower):
                    n_uniq = df[col].dropna().nunique()
                    if 2 <= n_uniq <= 10:
                        target_cols.append(col)
            if not target_cols:
                for col in synthetic.columns:
                    col_l = col.lower()
                    if col_l in ("churned", "churn", "is_churned", "status", "invoice_status", "plan_tier", "tier", "label", "target"):
                        n_uniq = df[col].dropna().nunique()
                        if 2 <= n_uniq <= 10:
                            target_cols.append(col)
            fc_lookup = state.requirement.field_constraints if state.requirement else {}
            for col in target_cols:
                allowed = (fc_lookup.get(col) or {}).get("allowed_values")
                pool = list(allowed) if allowed else list(df[col].dropna().unique())
                if len(pool) >= 2:
                    synthetic[col] = rng.choice(pool, size=target_rows)

        # Multivariate jitter on continuous numeric columns while respecting types
        for col in df.columns:
            col_lower = col.lower()
            if pd.api.types.is_numeric_dtype(df[col]):
                std_val = float(df[col].std()) if df[col].std() > 0 else 1.0
                min_val = float(df[col].min())
                max_val = float(df[col].max())

                is_int = pd.api.types.is_integer_dtype(df[col]) or all(
                    float(v).is_integer() for v in df[col].dropna()
                )

                if is_int:
                    jitter = rng.integers(-2, 3, size=target_rows)
                    synthetic[col] = (synthetic[col] + jitter).clip(lower=min_val, upper=max_val).astype(int)
                else:
                    noise = rng.normal(0, std_val * 0.05, size=target_rows)
                    synthetic[col] = (synthetic[col] + noise).clip(lower=min_val, upper=max_val).round(2)

            # Preserve ID sequences
            if "id" in col_lower or col_lower in ("code", "key", "number"):
                prefix = col.upper().replace("_ID", "").replace("ID", "") or "ID"
                synthetic[col] = [f"{prefix}-{i+1:04d}" for i in range(target_rows)]

        # Replace sensitive source identifiers with non-overlapping synthetic equivalents
        from app.tools.profiling import local_detect_sensitive_columns
        sensitive_cols = local_detect_sensitive_columns(dataset_path).get("sensitive_columns") or []
        fc_map_local = state.requirement.field_constraints if state.requirement else {}
        for col in sensitive_cols:
            if col not in synthetic.columns:
                continue
            col_l = col.lower()
            fc_col = fc_map_local.get(col) or {}
            if fc_col.get("id_prefix") or fc_col.get("allowed_values"):
                continue
            src_set = {str(v).strip().casefold() for v in df[col].dropna().tolist()}
            if "email" in col_l:
                synthetic[col] = [f"synth_{i+1}_{uuid.uuid4().hex[:6]}@synthetic.test" for i in range(target_rows)]
            elif "phone" in col_l or "mobile" in col_l or col_l == "tel":
                vals = []
                for _ in range(target_rows):
                    cand = str(int(rng.integers(2000000000, 9999999999, dtype=np.int64)))
                    while cand.casefold() in src_set:
                        cand = str(int(rng.integers(2000000000, 9999999999, dtype=np.int64)))
                    vals.append(cand)
                synthetic[col] = vals
            elif "address" in col_l or "street" in col_l:
                streets = ["Maple", "Cedar", "Pine", "Birch", "Willow", "Meadow", "Harbor", "Summit"]
                suffixes = ["Way", "Ct", "Pl", "Ter", "Cir"]
                synthetic[col] = [
                    f"{int(rng.integers(1000, 9999))} {rng.choice(streets)} {rng.choice(suffixes)} #{i+1}"
                    for i in range(target_rows)
                ]
            elif "name" in col_l or "company" in col_l or "merchant" in col_l:
                prefixes = ["Apex", "Nova", "Vertex", "Lumen", "Orion", "Strata", "Verve", "Solis"]
                roots = ["Labs", "Works", "Corp", "Group", "Systems", "Partners", "Tech", "Ventures"]
                vals = []
                for i in range(target_rows):
                    cand = f"{rng.choice(prefixes)} {rng.choice(roots)} {i+1}"
                    while cand.casefold() in src_set:
                        cand = f"{rng.choice(prefixes)} {rng.choice(roots)} {uuid.uuid4().hex[:4]}"
                    vals.append(cand)
                synthetic[col] = vals

        # Respect cross-column relationships (e.g. Tier vs Monthly Spend)
        cols_lower = [c.lower() for c in synthetic.columns]
        if "tier" in cols_lower and any("spend" in c for c in cols_lower):
            tier_col = synthetic.columns[cols_lower.index("tier")]
            spend_col = [c for c in synthetic.columns if "spend" in c.lower()][0]
            tier_ranges = {
                "Basic": (800, 1600),
                "Silver": (4000, 6000),
                "Gold": (7500, 11000),
                "Platinum": (18000, 27000),
            }
            new_spends = []
            for t in synthetic[tier_col]:
                low, high = tier_ranges.get(str(t).capitalize(), (1000, 10000))
                new_spends.append(round(float(rng.uniform(low, high)), 2))
            synthetic[spend_col] = new_spends

        # Enforce any parsed field-level, cross-column, and conditional business constraints
        field_constraints = state.requirement.field_constraints if state.requirement else {}
        if field_constraints:
            synthetic = GenerationAgent._apply_constraints_to_df(synthetic, field_constraints, rng)
        cross_rules = state.requirement.cross_column_rules if state.requirement else []
        if cross_rules:
            synthetic = GenerationAgent._enforce_cross_column_rules(
                synthetic, cross_rules, field_constraints, rng
            )
        conditional_rules = state.requirement.conditional_rules if state.requirement else []
        if conditional_rules:
            synthetic = GenerationAgent._enforce_conditional_rules(
                synthetic, conditional_rules, field_constraints, rng
            )

        # Write artifacts
        out_csv = output_dir / "synthetic.csv"
        out_json = output_dir / "synthetic.json"
        synthetic.to_csv(out_csv, index=False)
        synthetic.to_json(out_json, orient="records", indent=2)

        return GenerationResult(
            generation_id=str(uuid.uuid4()),
            status="completed",
            output_path=str(output_dir),
            tables=["synthetic"],
            row_counts={"synthetic": int(len(synthetic))},
        )

    @staticmethod
    def _enforce_cross_column_rules(
        df: pd.DataFrame,
        cross_rules: List[Dict[str, str]],
        fc_map: Dict[str, Dict[str, Any]],
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        """Enforce cross-column date and numeric ordering rules on a DataFrame."""
        target_rows = len(df)
        for rule in cross_rules:
            left = rule.get("left")
            right = rule.get("right")
            op = rule.get("op", ">")
            if not left or not right or left not in df.columns or right not in df.columns:
                continue

            l_dt = pd.to_datetime(df[left], errors="coerce")
            r_dt = pd.to_datetime(df[right], errors="coerce")
            is_date_pair = (
                ("date" in left.lower() or "date" in right.lower() or "time" in left.lower() or "time" in right.lower())
                and not l_dt.isna().any()
                and not r_dt.isna().any()
            )
            if is_date_pair:
                left_fc = fc_map.get(left, {})
                right_fc = fc_map.get(right, {})
                left_min = pd.to_datetime(left_fc.get("date_min", "1970-01-01"))
                left_max = pd.to_datetime(left_fc.get("date_max", "2099-12-31"))
                right_min = pd.to_datetime(right_fc.get("date_min", "1970-01-01"))
                right_max = pd.to_datetime(right_fc.get("date_max", "2099-12-31"))

                if op == "min_years_after":
                    years_req = int(rule.get("years", 18))
                    new_right_dates: List[str] = []
                    for ld, rd in zip(l_dt, r_dt):
                        cutoff = (
                            ld.replace(year=ld.year - years_req, day=28)
                            if (ld.month == 2 and ld.day == 29)
                            else ld.replace(year=ld.year - years_req)
                        )
                        if rd <= cutoff:
                            new_right_dates.append(rd.strftime("%Y-%m-%d"))
                        else:
                            upper = min(right_max, cutoff)
                            if right_min <= upper:
                                span = max(int((upper - right_min).days), 0)
                                off = int(rng.integers(0, span + 1))
                                new_right_dates.append((right_min + pd.Timedelta(days=off)).strftime("%Y-%m-%d"))
                            else:
                                new_right_dates.append(cutoff.strftime("%Y-%m-%d"))
                    df[right] = new_right_dates
                    continue

                force_nights = "nights" in df.columns or "nights" in fc_map
                if force_nights:
                    if "nights" in df.columns:
                        nights = np.maximum(pd.to_numeric(df["nights"], errors="coerce").fillna(1).astype(int).values, 1 if op == ">" else 0)
                    else:
                        nights_fc = fc_map.get("nights", {})
                        n_min = max(int(nights_fc.get("min", 1)), 1 if op == ">" else 0)
                        n_max = max(int(nights_fc.get("max", 14)), n_min)
                        nights = rng.integers(n_min, n_max + 1, size=target_rows)

                new_left_dates: List[str] = []
                new_right_dates: List[str] = []
                for idx_row, (ld, rd) in enumerate(zip(l_dt, r_dt)):
                    already_valid = (
                        (op == ">" and ld > rd)
                        or (op == ">=" and ld >= rd)
                        or (op == "<" and ld < rd)
                        or (op == "<=" and ld <= rd)
                    )
                    if already_valid and not force_nights:
                        new_left_dates.append(ld.strftime("%Y-%m-%d"))
                        new_right_dates.append(rd.strftime("%Y-%m-%d"))
                        continue

                    n_step = int(nights[idx_row]) if force_nights else int(rng.integers(1, 15))
                    if op in (">", ">="):
                        step = max(n_step, 1 if op == ">" else 0)
                        if op == ">" and rd >= left_max and right_min < left_max:
                            rd = max(right_min, left_max - pd.Timedelta(days=1))
                        cand = rd + pd.Timedelta(days=step)
                        cand = min(max(cand, left_min), left_max)
                        if op == ">" and cand <= rd and rd < left_max:
                            cand = rd + pd.Timedelta(days=1)
                    else:
                        min_gap = 1 if op == "<" else 0
                        upper = min(left_max, rd - pd.Timedelta(days=min_gap))
                        if left_min <= upper:
                            span = max(int((upper - left_min).days), 0)
                            off = int(rng.integers(0, span + 1))
                            cand = left_min + pd.Timedelta(days=off)
                        else:
                            cand = rd - pd.Timedelta(days=min_gap)
                            cand = min(max(cand, left_min), left_max)
                    new_left_dates.append(cand.strftime("%Y-%m-%d"))
                    new_right_dates.append(rd.strftime("%Y-%m-%d"))

                df[left] = new_left_dates
                df[right] = new_right_dates
            else:
                l_num = pd.to_numeric(df[left], errors="coerce")
                r_num = pd.to_numeric(df[right], errors="coerce")
                if not l_num.isna().any() and not r_num.isna().any():
                    left_fc = fc_map.get(left, {})
                    is_int_l = left_fc.get("is_int", pd.api.types.is_integer_dtype(df[left]))
                    lo_b = left_fc.get("min")
                    hi_b = left_fc.get("max")
                    adjusted = []
                    for lv, rv in zip(l_num, r_num):
                        val = float(lv)
                        rval = float(rv)
                        delta = 1.0 if is_int_l else max(abs(rval) * 0.05, 0.01)
                        if op == ">" and val <= rval:
                            val = rval + delta
                        elif op == ">=" and val < rval:
                            val = rval
                        elif op == "<" and val >= rval:
                            val = rval - delta
                        elif op == "<=" and val > rval:
                            val = rval
                        if lo_b is not None:
                            val = max(val, float(lo_b))
                        if hi_b is not None:
                            val = min(val, float(hi_b))
                        adjusted.append(int(round(val)) if is_int_l else round(val, 2))
                    df[left] = adjusted
        return df

    @staticmethod
    def _sample_dates(rng: np.random.Generator, date_min: str, date_max: str, count: int) -> list[str]:
        start = pd.Timestamp(date_min)
        end = pd.Timestamp(date_max)
        if end < start:
            start, end = end, start
        span_days = max(int((end - start).days), 1)
        offsets = rng.integers(0, span_days + 1, size=count)
        return [(start + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in offsets]

    @staticmethod
    def _apply_constraints_to_df(
        df: pd.DataFrame, field_constraints: Dict[str, Dict[str, Any]], rng: np.random.Generator
    ) -> pd.DataFrame:
        n = len(df)
        for col, fc in field_constraints.items():
            if col not in df.columns:
                continue
            if fc.get("id_prefix"):
                width = int(fc.get("id_width", 3))
                df[col] = [f"{fc['id_prefix']}{i+1:0{width}d}" for i in range(n)]
            elif fc.get("allowed_values"):
                df[col] = rng.choice(fc["allowed_values"], size=n)
            elif fc.get("digit_length"):
                n_dig = int(fc["digit_length"])
                lo_d = 2 * (10 ** (n_dig - 1)) if n_dig >= 10 else (10 ** (n_dig - 1) if n_dig > 1 else 0)
                hi_d = (10 ** n_dig) - 1
                vals = rng.integers(lo_d, hi_d + 1, size=n, dtype=np.int64)
                df[col] = [str(int(v)) for v in vals]
            elif fc.get("alpha_length"):
                n_alpha = int(fc["alpha_length"])
                case_mode = fc.get("alpha_case", "upper")
                alphabet = list(
                    "abcdefghijklmnopqrstuvwxyz" if case_mode == "lower"
                    else ("ABCDEFGHIJKLMNOPQRSTUVWXYZ" if case_mode == "upper" else "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
                )
                df[col] = ["".join(rng.choice(alphabet, size=n_alpha)) for _ in range(n)]
            elif fc.get("format_type") == "email":
                df[col] = [f"synth_{i+1}_{uuid.uuid4().hex[:6]}@synthetic.test" for i in range(n)]
            elif fc.get("format_type") == "ipv4":
                df[col] = GenerationAgent._sample_ipv4(rng, n)
            elif fc.get("format_type") == "uuid":
                df[col] = GenerationAgent._sample_uuid(rng, n)
            elif fc.get("format_type") == "url":
                df[col] = [f"https://example-{i+1}.com" for i in range(n)]
            elif fc.get("date_min") and fc.get("date_max"):
                df[col] = GenerationAgent._sample_dates(rng, fc["date_min"], fc["date_max"], n)
            elif "min" in fc or "max" in fc:
                lo = fc.get("min", 0)
                hi = fc.get("max", lo + 100)
                if fc.get("is_int", True):
                    df[col] = rng.integers(int(lo), int(hi) + 1, size=n)
                else:
                    df[col] = rng.uniform(float(lo), float(hi), size=n).round(2)
        return df

    @staticmethod
    def _sample_ipv4(rng: np.random.Generator, count: int) -> list[str]:
        first_pool = [10, 45, 52, 64, 104, 138, 151, 172, 185, 192, 203, 208]
        o1 = rng.choice(first_pool, size=count)
        o2 = rng.integers(1, 255, size=count)
        o3 = rng.integers(0, 256, size=count)
        o4 = rng.integers(1, 255, size=count)
        return [f"{int(a)}.{int(b)}.{int(c)}.{int(d)}" for a, b, c, d in zip(o1, o2, o3, o4)]

    @staticmethod
    def _sample_uuid(rng: np.random.Generator, count: int) -> list[str]:
        raw = rng.integers(0, 256, size=(count, 16), dtype=np.uint8)
        raw[:, 6] = (raw[:, 6] & 0x0F) | 0x40
        raw[:, 8] = (raw[:, 8] & 0x3F) | 0x80
        return [str(uuid.UUID(bytes=bytes(row.tolist()))) for row in raw]

    @staticmethod
    def _sample_value_for_predicates(
        col: str,
        active_preds: List[Dict[str, Any]],
        fc: Dict[str, Any],
        rng: np.random.Generator,
        existing_series: pd.Series,
    ) -> Any:
        from app.tools.constraints import evaluate_scalar_predicate

        cat_ops = {"==", "!=", "in", "not_in"}
        allowed = fc.get("allowed_values")
        is_categorical = bool(allowed) or any(
            pred.get("op") in cat_ops and isinstance(pred.get("value"), (str, list, tuple, set))
            for pred in active_preds
        )
        if is_categorical:
            if allowed:
                pool = list(allowed)
            else:
                eq_candidates: List[str] = []
                for p in active_preds:
                    if p.get("op") == "==":
                        eq_candidates.append(str(p.get("value")))
                    elif p.get("op") == "in" and isinstance(p.get("value"), (list, tuple, set)):
                        eq_candidates.extend(str(x) for x in p["value"])
                pool = eq_candidates or [str(v) for v in existing_series.dropna().unique().tolist()]

            valid = [cand for cand in pool if all(evaluate_scalar_predicate(cand, p) for p in active_preds)]
            if not valid:
                raise ValueError(
                    f"Unsatisfiable conditional constraints on column '{col}': {active_preds}"
                )
            chosen = rng.choice(valid)
            return chosen.item() if hasattr(chosen, "item") else chosen

        is_date = bool(fc.get("date_min") or fc.get("date_max")) or any(
            p.get("op") == "date_between"
            or (
                isinstance(p.get("value"), str)
                and bool(pd.notna(pd.to_datetime(p.get("value"), errors="coerce")))
            )
            for p in active_preds
        )
        if is_date:
            d_lo = pd.to_datetime(fc.get("date_min", "1970-01-01"))
            d_hi = pd.to_datetime(fc.get("date_max", "2099-12-31"))
            for p in active_preds:
                op = p.get("op")
                val = p.get("value")
                if op == "date_between" and isinstance(val, (list, tuple)) and len(val) == 2:
                    d_lo = max(d_lo, pd.to_datetime(val[0]))
                    d_hi = min(d_hi, pd.to_datetime(val[1]))
                elif op in (">=", ">") and val is not None:
                    dv = pd.to_datetime(val) + pd.Timedelta(days=1 if op == ">" else 0)
                    d_lo = max(d_lo, dv)
                elif op in ("<=", "<") and val is not None:
                    dv = pd.to_datetime(val) - pd.Timedelta(days=1 if op == "<" else 0)
                    d_hi = min(d_hi, dv)
            if d_lo > d_hi:
                raise ValueError(f"Unsatisfiable conditional date range on '{col}': [{d_lo}, {d_hi}]")
            return GenerationAgent._sample_dates(rng, d_lo.strftime("%Y-%m-%d"), d_hi.strftime("%Y-%m-%d"), 1)[0]

        # Numeric constraints
        lo = float(fc["min"]) if "min" in fc else -1e9
        hi = float(fc["max"]) if "max" in fc else 1e9
        is_int = bool(fc.get("is_int", pd.api.types.is_integer_dtype(existing_series)))
        eps = 1.0 if is_int else 0.01
        lo_strict = False
        hi_strict = False
        excluded_nums: set[float] = set()
        allowed_num_set: Optional[list[float]] = None

        for p in active_preds:
            op = p.get("op")
            val = p.get("value")
            if op == "==" and val is not None:
                v_f = float(val)
                lo = max(lo, v_f)
                hi = min(hi, v_f)
            elif op == "!=" and val is not None:
                excluded_nums.add(float(val))
            elif op == "in" and isinstance(val, (list, tuple, set)):
                cand_floats = [float(x) for x in val]
                allowed_num_set = (
                    cand_floats if allowed_num_set is None
                    else [x for x in allowed_num_set if x in cand_floats]
                )
            elif op == "not_in" and isinstance(val, (list, tuple, set)):
                excluded_nums.update(float(x) for x in val)
            elif op == "between" and isinstance(val, (list, tuple)) and len(val) == 2:
                lo = max(lo, float(val[0]))
                hi = min(hi, float(val[1]))
            elif op == ">=" and val is not None:
                lo = max(lo, float(val))
            elif op == ">" and val is not None:
                v_f = float(val)
                if v_f >= lo:
                    lo = v_f
                    lo_strict = True
            elif op == "<=" and val is not None:
                hi = min(hi, float(val))
            elif op == "<" and val is not None:
                v_f = float(val)
                if v_f <= hi:
                    hi = v_f
                    hi_strict = True

        if lo_strict:
            lo += eps
        if hi_strict:
            hi -= eps
        if lo > hi:
            raise ValueError(f"Unsatisfiable conditional numeric bounds on '{col}': [{lo}, {hi}]")

        if allowed_num_set is not None:
            valid_nums = [
                v for v in allowed_num_set
                if lo <= v <= hi and v not in excluded_nums
            ]
            if not valid_nums:
                raise ValueError(f"Unsatisfiable numeric set on '{col}': {active_preds}")
            pick = float(rng.choice(valid_nums))
            return int(round(pick)) if is_int else round(pick, 2)

        if is_int:
            i_lo = int(np.ceil(lo))
            i_hi = int(np.floor(hi))
            if i_lo > i_hi:
                raise ValueError(f"Unsatisfiable integer bounds on '{col}': [{i_lo}, {i_hi}]")
            if i_lo == i_hi and float(i_lo) in excluded_nums:
                raise ValueError(f"Unsatisfiable integer exclusions on '{col}': {active_preds}")
            for _ in range(32):
                cand_i = int(rng.integers(i_lo, i_hi + 1))
                if float(cand_i) not in excluded_nums:
                    return cand_i
            valid_range = [v for v in range(i_lo, i_hi + 1) if float(v) not in excluded_nums]
            if not valid_range:
                raise ValueError(f"Unsatisfiable integer exclusions on '{col}': {active_preds}")
            return int(rng.choice(valid_range))

        if abs(hi - lo) < 1e-9:
            val_eq = round(lo, 2)
            if val_eq in excluded_nums:
                raise ValueError(f"Unsatisfiable float bounds/exclusions on '{col}': {active_preds}")
            return val_eq
        for _ in range(32):
            sampled = round(float(rng.uniform(lo, hi)), 2)
            sampled = min(max(sampled, round(lo, 2)), round(hi, 2))
            if sampled not in excluded_nums:
                return sampled
        return min(max(round(lo, 2), round(lo, 2)), round(hi, 2))

    @staticmethod
    def _enforce_conditional_rules(
        df: pd.DataFrame,
        conditional_rules: List[Dict[str, Any]],
        fc_map: Dict[str, Dict[str, Any]],
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        from app.tools.constraints import evaluate_scalar_predicate

        if df.empty or not conditional_rules:
            return df

        active_rules = [
            r for r in conditional_rules
            if (r.get("when") and r.get("then"))
            and all(
                p.get("column") in df.columns
                for p in (*(r.get("when") or []), *(r.get("then") or []))
            )
        ]
        if not active_rules:
            return df

        def _negate_pred(pred: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
            col_n = pred["column"]
            op = pred.get("op")
            val = pred.get("value")
            neg_map = {
                "==": "!=",
                "!=": "==",
                "in": "not_in",
                "not_in": "in",
                ">=": "<",
                ">": "<=",
                "<=": ">",
                "<": ">=",
            }
            if op in neg_map:
                return [{"column": col_n, "op": neg_map[op], "value": val}]
            return None

        max_passes = max(8, len(active_rules) * 3)
        for _ in range(max_passes):
            changed_any = False
            for idx in df.index:
                grouped_then: Dict[str, List[Dict[str, Any]]] = {}
                grouped_rules: Dict[str, List[Dict[str, Any]]] = {}
                for rule in active_rules:
                    when_ok = all(
                        evaluate_scalar_predicate(df.at[idx, p["column"]], p)
                        for p in rule["when"]
                    )
                    if not when_ok:
                        continue
                    for t_pred in rule["then"]:
                        grouped_then.setdefault(t_pred["column"], []).append(t_pred)
                        grouped_rules.setdefault(t_pred["column"], []).append(rule)

                row_restarted = False
                for target_col, preds in grouped_then.items():
                    cur_val = df.at[idx, target_col]
                    if all(evaluate_scalar_predicate(cur_val, p) for p in preds):
                        continue
                    try:
                        new_val = GenerationAgent._sample_value_for_predicates(
                            target_col,
                            preds,
                            fc_map.get(target_col, {}),
                            rng,
                            df[target_col],
                        )
                    except ValueError:
                        matched = grouped_rules.get(target_col, [])
                        # Deduplicate rules preserving order
                        unique_rules = []
                        seen_sigs = set()
                        for mr in matched:
                            sig = tuple(
                                (p["column"], p["op"], json.dumps(p["value"], sort_keys=True, default=str))
                                for p in mr["when"]
                            )
                            if sig not in seen_sigs:
                                seen_sigs.add(sig)
                                unique_rules.append((sig, mr))
                        # Identical triggers with conflicting consequences are genuinely unsatisfiable
                        if len(unique_rules) < 2:
                            raise
                        shared_preds = set.intersection(*(set(sig) for sig, _ in unique_rules))
                        resolved = False
                        # Prefer falsifying non-shared antecedent predicates on larger/numeric domains first
                        candidates = []
                        for sig, mr in reversed(unique_rules):
                            for wp in mr["when"]:
                                w_sig = (wp["column"], wp["op"], json.dumps(wp["value"], sort_keys=True, default=str))
                                if w_sig in shared_preds:
                                    continue
                                w_fc = fc_map.get(wp["column"], {})
                                is_cat_like = bool(w_fc.get("allowed_values"))
                                candidates.append((1 if is_cat_like else 0, wp))
                        candidates.sort(key=lambda item: item[0])
                        for _, wp in candidates:
                            neg_preds = _negate_pred(wp)
                            if not neg_preds:
                                continue
                            w_col = wp["column"]
                            extra_then = grouped_then.get(w_col, [])
                            try:
                                alt_val = GenerationAgent._sample_value_for_predicates(
                                    w_col,
                                    neg_preds + extra_then,
                                    fc_map.get(w_col, {}),
                                    rng,
                                    df[w_col],
                                )
                                df.at[idx, w_col] = alt_val
                                changed_any = True
                                resolved = True
                                row_restarted = True
                                break
                            except ValueError:
                                continue
                        if not resolved:
                            raise
                        break
                    df.at[idx, target_col] = new_val
                    changed_any = True

                if row_restarted:
                    continue

            if not changed_any:
                break

        return df

    @staticmethod
    def _generate_chunked_with_validation(
        user_request: str,
        target_rows: int,
        random_seed: int,
        columns: list[str],
        field_constraints: Optional[Dict[str, Dict[str, Any]]] = None,
        cross_column_rules: Optional[List[Dict[str, str]]] = None,
        paired_constraints: Optional[List[Dict[str, Any]]] = None,
        semantic_hints: Optional[Dict[str, List[str]]] = None,
        conditional_rules: Optional[List[Dict[str, Any]]] = None,
        paired_semantic_hints: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[Optional[pd.DataFrame], List[str], Optional[str]]:
        """Generate data in chunks with all-or-nothing validation.

        Returns (df, logs, failure_reason); df is None if any chunk or combined
        dataset fails validation (no data published).
        """
        from app.tools.constraints import validate_synthetic_dataframe

        logs: List[str] = []
        chunk_size = min(10_000, max(target_rows, 1))
        num_chunks = (target_rows + chunk_size - 1) // chunk_size

        all_chunks = []
        global_row_offset = 0

        for chunk_idx in range(num_chunks):
            chunk_rows = min(chunk_size, target_rows - global_row_offset)
            chunk_seed = random_seed + chunk_idx

            logs.append(f"Generating chunk {chunk_idx + 1}/{num_chunks} ({chunk_rows} rows)")

            chunk_df = GenerationAgent._generate_from_scratch(
                user_request=user_request,
                target_rows=chunk_rows,
                random_seed=chunk_seed,
                columns=columns,
                field_constraints=field_constraints,
                cross_column_rules=cross_column_rules,
                paired_constraints=paired_constraints,
                semantic_hints=semantic_hints,
                row_offset=global_row_offset,
                conditional_rules=conditional_rules,
                paired_semantic_hints=paired_semantic_hints,
            )

            check = validate_synthetic_dataframe(
                chunk_df,
                target_rows=chunk_rows,
                required_columns=columns,
                field_constraints=field_constraints or {},
                cross_column_rules=cross_column_rules or [],
                paired_constraints=paired_constraints or [],
                conditional_rules=conditional_rules or [],
            )

            if not check["passed"]:
                reason = check["critical_failures"][0] if check["critical_failures"] else "unknown validation failure"
                logs.append(
                    f"Chunk {chunk_idx + 1} validation FAILED. Rule: {reason}. Stopping generation - no data published."
                )
                return None, logs, f"Chunk {chunk_idx + 1} validation failed: {reason}"

            logs.append(f"Chunk {chunk_idx + 1} validation PASSED (score: {check['score']:.2f})")
            all_chunks.append(chunk_df)
            global_row_offset += chunk_rows

        final_df = pd.concat(all_chunks, ignore_index=True)

        # Full dataset all-or-nothing check across chunk boundaries (e.g. global ID uniqueness)
        if num_chunks > 1:
            full_check = validate_synthetic_dataframe(
                final_df,
                target_rows=target_rows,
                required_columns=columns,
                field_constraints=field_constraints or {},
                cross_column_rules=cross_column_rules or [],
                paired_constraints=paired_constraints or [],
                conditional_rules=conditional_rules or [],
            )
            if not full_check["passed"]:
                reason = full_check["critical_failures"][0] if full_check["critical_failures"] else "cross-chunk failure"
                logs.append(f"Cross-chunk validation FAILED. Rule: {reason}. Stopping generation - no data published.")
                return None, logs, f"Cross-chunk validation failed: {reason}"

        logs.append(f"All {num_chunks} chunks validated successfully. Total rows: {len(final_df)}")
        return final_df, logs, None

    @staticmethod
    def _generate_from_scratch(
        user_request: str,
        target_rows: int,
        random_seed: int,
        columns: list[str],
        field_constraints: Optional[Dict[str, Dict[str, Any]]] = None,
        cross_column_rules: Optional[List[Dict[str, str]]] = None,
        paired_constraints: Optional[List[Dict[str, Any]]] = None,
        semantic_hints: Optional[Dict[str, List[str]]] = None,
        row_offset: int = 0,
        conditional_rules: Optional[List[Dict[str, Any]]] = None,
        paired_semantic_hints: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(random_seed or 42)
        req_lower = (user_request or "").lower()
        fc_map = field_constraints or {}
        hints_map = semantic_hints or {}
        paired_sem_map = paired_semantic_hints or {}
        cross_rules = cross_column_rules or []
        paired_list = paired_constraints or []
        data: Dict[str, Any] = {}

        # 0. Pre-sample any paired/dependent column groups coherently
        for dep in paired_list:
            dep_cols = dep.get("columns") or []
            mapping = dep.get("mapping") or {}
            if len(dep_cols) < 2 or not mapping:
                continue
            k_col, v_col = dep_cols[0], dep_cols[1]
            if k_col not in columns or v_col not in columns:
                continue
            allowed_keys = (fc_map.get(k_col) or {}).get("allowed_values")
            if allowed_keys:
                valid_keys = [k for k in allowed_keys if k in mapping]
                if not valid_keys:
                    valid_keys = list(mapping.keys())
            else:
                valid_keys = list(mapping.keys())
            if valid_keys:
                chosen_keys = rng.choice(valid_keys, size=target_rows)
                data[k_col] = list(chosen_keys)
                mapped_vals = []
                for k in chosen_keys:
                    target_spec = mapping[str(k)]
                    if isinstance(target_spec, (list, tuple)):
                        mapped_vals.append(str(rng.choice(list(target_spec))))
                    else:
                        mapped_vals.append(str(target_spec))
                data[v_col] = mapped_vals

        full_names = [
            "Aarav Sharma", "Priya Patel", "Rohan Mehta", "Ananya Iyer", "Kavya Nair",
            "Vikram Singh", "Neha Gupta", "Aditya Verma", "Sneha Rao", "Rahul Joshi",
            "Ishaan Kapoor", "Meera Reddy", "Siddharth Malhotra", "Pooja Deshmukh", "Arjun Menon",
            "Divya Krishnan", "Karan Bhatia", "Nisha Chatterjee", "Varun Kulkarni", "Ritu Saxena",
            "Nikhil Agarwal", "Shreya Banerjee", "Tanmay Kulkarni", "Aditi Tiwari", "Manish Bansal",
        ]

        entity_name_keywords = (
            "hotel", "company", "product", "store", "restaurant", "airline",
            "bank", "branch", "project", "hospital", "merchant", "vendor",
            "supplier", "brand", "organization", "org",
        )

        for col in columns:
            if col in data:
                continue
            col_l = col.lower()
            fc = fc_map.get(col, {})

            # 1. Explicit constraint-driven generation takes highest priority
            if fc.get("id_prefix"):
                width = int(fc.get("id_width", 3))
                data[col] = [f"{fc['id_prefix']}{row_offset + i + 1:0{width}d}" for i in range(target_rows)]
                continue

            if fc.get("allowed_values"):
                data[col] = rng.choice(fc["allowed_values"], size=target_rows)
                continue

            if fc.get("digit_length"):
                n_dig = int(fc["digit_length"])
                lo_d = 10 ** (n_dig - 1) if n_dig > 1 else 0
                hi_d = (10 ** n_dig) - 1
                if n_dig >= 10:
                    lo_d = 2 * (10 ** (n_dig - 1))
                vals = rng.integers(lo_d, hi_d + 1, size=target_rows, dtype=np.int64)
                data[col] = [str(int(v)) for v in vals]
                continue

            if fc.get("alpha_length"):
                n_alpha = int(fc["alpha_length"])
                case_mode = fc.get("alpha_case", "upper")
                if case_mode == "lower":
                    alphabet = list("abcdefghijklmnopqrstuvwxyz")
                elif case_mode == "upper":
                    alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                else:
                    alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
                data[col] = ["".join(rng.choice(alphabet, size=n_alpha)) for _ in range(target_rows)]
                continue

            if fc.get("format_type") == "email":
                data[col] = [f"user_{row_offset + i + 1}@example.com" for i in range(target_rows)]
                continue

            if fc.get("format_type") == "ipv4":
                data[col] = GenerationAgent._sample_ipv4(rng, target_rows)
                continue

            if fc.get("format_type") == "uuid":
                data[col] = GenerationAgent._sample_uuid(rng, target_rows)
                continue

            if fc.get("format_type") == "url":
                data[col] = [f"https://example-{row_offset + i + 1}.com" for i in range(target_rows)]
                continue

            if fc.get("date_min") and fc.get("date_max"):
                data[col] = GenerationAgent._sample_dates(rng, fc["date_min"], fc["date_max"], target_rows)
                continue

            if ("min" in fc or "max" in fc) and not (
                isinstance(fc.get("min"), str) and "-" in str(fc.get("min"))
            ):
                lo = fc.get("min", 0)
                hi = fc.get("max", lo + 100)
                if fc.get("is_int", True):
                    data[col] = rng.integers(int(lo), int(hi) + 1, size=target_rows)
                else:
                    data[col] = rng.uniform(float(lo), float(hi), size=target_rows).round(2)
                continue

            # 2. LLM-provided semantic entity pool for domain columns (e.g. hotel_name, airline, etc.)
            # Skip ID columns to ensure uniqueness
            if col in hints_map and len(hints_map[col]) >= 2 and "id" not in col_l:
                pool = hints_map[col]
                data[col] = rng.choice(pool, size=target_rows, replace=(target_rows > len(pool)))
                continue

            # 3. Domain-aware defaults when no explicit constraint/hint was specified
            if "id" in col_l or col_l in ("code", "key", "number"):
                prefix = col.upper().replace("_ID", "").replace("ID", "") or "ID"
                data[col] = [f"{prefix}-{row_offset + i + 1:04d}" for i in range(target_rows)]

            elif col_l == "age":
                data[col] = rng.integers(18, 75, size=target_rows)

            elif "name" in col_l:
                if any(ek in col_l for ek in entity_name_keywords):
                    if "hotel" in col_l:
                        entity_pool = [
                            "The Taj Mahal Palace", "Oberoi Udaivilas", "ITC Grand Chola",
                            "Leela Palace Bengaluru", "JW Marriott Juhu", "Radisson Blu Plaza",
                            "Hyatt Regency", "Novotel Imagicaa", "Trident Nariman Point", "Alila Diwa",
                        ]
                    else:
                        entity_pool = [
                            "Northstar Retail", "Metro Grocers", "Apex Logistics", "Summit Healthcare",
                            "Horizon Travel", "City Utilities", "Vanguard Goods", "BlueRiver Services",
                            "Pinnacle Foods", "Crestline Supply",
                        ]
                    data[col] = rng.choice(entity_pool, size=target_rows)
                else:
                    replace = target_rows > len(full_names)
                    data[col] = rng.choice(full_names, size=target_rows, replace=replace)

            # Email / Phone / Address / ZIP / IP fallbacks
            elif "email" in col_l:
                data[col] = [f"user_{row_offset + i + 1}@example.com" for i in range(target_rows)]

            elif "ip_address" in col_l or col_l in ("ip", "ipv4", "client_ip", "source_ip"):
                data[col] = GenerationAgent._sample_ipv4(rng, target_rows)

            elif "phone" in col_l or "mobile" in col_l or col_l == "tel":
                vals = rng.integers(2000000000, 10000000000, size=target_rows, dtype=np.int64)
                data[col] = [str(int(v)) for v in vals]

            elif "address" in col_l or "street" in col_l:
                streets = ["Oak", "Maple", "Cedar", "Pine", "Main", "Park", "Elm", "Sunset", "Lakeview"]
                suffixes = ["St", "Ave", "Blvd", "Dr", "Ln"]
                nums = rng.integers(100, 9999, size=target_rows)
                st_names = rng.choice(streets, size=target_rows)
                sfx = rng.choice(suffixes, size=target_rows)
                data[col] = [f"{int(n)} {s} {t}" for n, s, t in zip(nums, st_names, sfx)]

            elif "zip" in col_l or "postal" in col_l:
                vals = rng.integers(10001, 100000, size=target_rows, dtype=np.int64)
                data[col] = [str(int(v)) for v in vals]

            elif col_l in ("state", "state_code"):
                data[col] = ["".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), size=2)) for _ in range(target_rows)]

            # Gender / Sex
            elif "gender" in col_l or "sex" in col_l:
                data[col] = rng.choice(["Female", "Male", "Other"], size=target_rows, p=[0.50, 0.48, 0.02])

            # City / Location
            elif "city" in col_l or "location" in col_l:
                data[col] = rng.choice(["Mumbai", "Bengaluru", "Delhi", "Pune", "Chennai", "Hyderabad"], size=target_rows)

            # Tier / Class / Level
            elif "tier" in col_l or "level" in col_l:
                data[col] = rng.choice(["Basic", "Silver", "Gold", "Platinum"], size=target_rows)

            # Medical Condition (Healthcare)
            elif "condition" in col_l or "diagnosis" in col_l:
                data[col] = rng.choice(["Healthy", "Hypertension", "Type 2 Diabetes", "Asthma", "Arrhythmia"], size=target_rows)

            # Payment method (E-commerce / Retail)
            elif "payment" in col_l:
                data[col] = rng.choice(["Credit Card", "UPI", "Net Banking", "Debit Card", "Cash on Delivery"], size=target_rows)

            # Order Status
            elif "order_status" in col_l:
                data[col] = rng.choice(["Completed", "Shipped", "Processing", "Cancelled"], size=target_rows, p=[0.60, 0.25, 0.10, 0.05])

            # Approval Status (Loan / Banking)
            elif "approval" in col_l:
                data[col] = rng.choice(["Approved", "Rejected", "Pending"], size=target_rows, p=[0.65, 0.25, 0.10])

            # Employment Type (HR / Banking)
            elif "employment" in col_l:
                data[col] = rng.choice(["Salaried", "Self-Employed", "Business Owner", "Contractor"], size=target_rows, p=[0.60, 0.25, 0.10, 0.05])

            # Experience / Tenure (HR)
            elif "experience" in col_l or "tenure" in col_l:
                data[col] = rng.integers(1, 25, size=target_rows)

            # Performance Rating (HR)
            elif "rating" in col_l:
                data[col] = [round(float(rng.uniform(2.5, 5.0)), 1) for _ in range(target_rows)]

            # Blood pressure / Cholesterol / Vitals
            elif "blood" in col_l or "pressure" in col_l or "bp" in col_l:
                data[col] = rng.integers(105, 160, size=target_rows)
            elif "cholesterol" in col_l:
                data[col] = rng.integers(145, 275, size=target_rows)

            # Credit score
            elif "credit" in col_l or "score" in col_l:
                data[col] = rng.integers(580, 850, size=target_rows)

            # Card Network / Card Type
            elif "network" in col_l or "card_type" in col_l:
                data[col] = rng.choice(["Visa", "Mastercard", "RuPay", "Amex"], size=target_rows, p=[0.45, 0.35, 0.15, 0.05])

            # Merchant Category
            elif "merchant" in col_l:
                data[col] = rng.choice(["Groceries", "Electronics", "Travel", "Dining", "Fuel", "E-Commerce"], size=target_rows)

            # Country
            elif "country" in col_l:
                data[col] = rng.choice(["India", "USA", "UK", "Singapore", "UAE", "Germany"], size=target_rows, p=[0.60, 0.15, 0.10, 0.05, 0.05, 0.05])

            # Category / Department / Type
            elif "category" in col_l or "department" in col_l or "dept" in col_l:
                if "dept" in col_l or "department" in col_l:
                    data[col] = rng.choice(["Engineering", "HR", "Marketing", "Sales", "Finance"], size=target_rows)
                else:
                    data[col] = rng.choice(["Electronics", "Fashion", "Home & Kitchen", "Books", "Beauty & Care"], size=target_rows)

            # Spend / Amount / Salary / Price / Income / Revenue / Loan
            elif any(w in col_l for w in ("spend", "amount", "salary", "price", "income", "cost", "revenue", "fee", "loan")):
                if "salary" in col_l or "income" in col_l:
                    data[col] = rng.integers(35000, 150000, size=target_rows)
                elif "loan" in col_l:
                    data[col] = rng.integers(50000, 2500000, size=target_rows)
                elif "spend" in col_l:
                    if "tier" in data:
                        tier_spend = {"Basic": (800, 1500), "Silver": (4000, 5500), "Gold": (7500, 10500), "Platinum": (19000, 26500)}
                        data[col] = [round(float(rng.uniform(*tier_spend.get(t, (1000, 10000)))), 2) for t in data["tier"]]
                    else:
                        data[col] = rng.uniform(800.0, 25000.0, size=target_rows).round(2)
                else:
                    data[col] = rng.uniform(25.0, 4500.0, size=target_rows).round(2)

            # Churn / Fraud / Boolean / Flag
            elif any(w in col_l for w in ("churn", "fraud", "active", "flag", "is_", "has_", "diabetic")):
                p1 = 0.50 if "balanc" in req_lower else (0.15 if "fraud" in col_l else 0.25)
                data[col] = rng.choice([0, 1], size=target_rows, p=[1 - p1, p1])

            elif "status" in col_l:
                data[col] = rng.choice(["Active", "Pending", "Completed", "Cancelled"], size=target_rows, p=[0.60, 0.20, 0.15, 0.05])

            # Dates - use field_constraints if available
            elif "date" in col_l:
                fc = fc_map.get(col, {})
                date_min = fc.get("date_min", "2020-01-01")
                date_max = fc.get("date_max", "2026-12-31")
                data[col] = GenerationAgent._sample_dates(rng, date_min, date_max, target_rows)

            # Numeric or Integer Fallback
            else:
                data[col] = rng.integers(10, 100, size=target_rows)

        df = pd.DataFrame(data, columns=columns)

        # 3b. Align child descriptive entities to parent category columns when semantic hints exist
        for child_col, sem_spec in paired_sem_map.items():
            if child_col not in df.columns:
                continue
            key_col = sem_spec.get("key_column")
            group_pools = sem_spec.get("pools") or {}
            if not key_col or key_col not in df.columns or not group_pools:
                continue
            pool_ci = {str(k).strip().lower(): v for k, v in group_pools.items() if v}
            aligned_vals = []
            for idx in df.index:
                k_val = str(df.at[idx, key_col]).strip().lower()
                cands = pool_ci.get(k_val)
                if cands:
                    aligned_vals.append(str(rng.choice(cands)))
                else:
                    aligned_vals.append(df.at[idx, child_col])
            df[child_col] = aligned_vals

        # 4. Enforce cross-column ordering rules (dates and numerics, any domain)
        if cross_rules:
            df = GenerationAgent._enforce_cross_column_rules(df, cross_rules, fc_map, rng)

        # 5. Realistic correlation pass (e.g. room_type + stay length -> total_amount within bounds)
        if "room_type" in df.columns and "total_amount" in df.columns:
            amt_fc = fc_map.get("total_amount", {})
            lo_b = float(amt_fc.get("min", 2000))
            hi_b = float(amt_fc.get("max", 100000))
            is_int_amt = amt_fc.get("is_int", True)

            # Scale rate ranges to fit within the constraint bounds
            # Assume max 14 nights for scaling
            max_nights = 14
            rate_map = {
                "standard": (lo_b / max_nights, lo_b * 2 / max_nights),
                "deluxe": (lo_b * 2 / max_nights, lo_b * 4 / max_nights),
                "suite": (lo_b * 4 / max_nights, lo_b * 7 / max_nights),
                "presidential": (lo_b * 7 / max_nights, hi_b / max_nights),
            }

            # Use nights column if available, otherwise calculate from dates
            if "nights" in df.columns:
                nights_arr = df["nights"].values
            elif "check_in_date" in df.columns and "check_out_date" in df.columns:
                d_in = pd.to_datetime(df["check_in_date"])
                d_out = pd.to_datetime(df["check_out_date"])
                nights_arr = np.maximum((d_out - d_in).dt.days.values, 1)
            else:
                nights_fc = fc_map.get("nights", {})
                n_min = int(nights_fc.get("min", 1))
                n_max = int(nights_fc.get("max", 14))
                nights_arr = rng.integers(n_min, n_max + 1, size=target_rows)

            correlated = []
            for rt, n_stay in zip(df["room_type"], nights_arr):
                r_lo, r_hi = rate_map.get(str(rt).lower(), (lo_b / max_nights, hi_b / max_nights))
                val = float(rng.uniform(r_lo, r_hi)) * int(n_stay)
                val = min(max(val, lo_b), hi_b)
                correlated.append(int(round(val)) if is_int_amt else round(val, 2))
            df["total_amount"] = correlated

        # 6. Enforce conditional & value-dependent business constraints across columns
        cond_rules = conditional_rules or []
        if cond_rules:
            df = GenerationAgent._enforce_conditional_rules(df, cond_rules, fc_map, rng)

        return df

    # DEPRECATED: LLM should not write rows directly.
    # LLM role: write specs and small value lists. Code role: make the data.
    # This method is kept for reference but not called in the main flow.
    async def _llm_generate_records(
        self,
        state: GraphState,
        columns: list[str],
        target_rows: int,
        field_constraints: Dict[str, Dict[str, Any]],
    ) -> Optional[pd.DataFrame]:
        """DEPRECATED: Try synthesizing records via LLM for arbitrary domains, strictly validated.

        This method is no longer used. LLM should write specs and value lists, not rows.
        """
        from app.tools.constraints import validate_synthetic_dataframe

        sys_prompt = (
            "You are a synthetic data generator. Output ONLY a valid JSON array of objects. "
            "Follow the exact row count, exact column names, and every condition strictly."
        )
        usr_prompt = (
            f"User request:\n{state.user_request}\n\n"
            f"Required exact columns (in order): {columns}\n"
            f"Target exact rows: {target_rows}\n"
            f"Parsed constraints: {json.dumps(field_constraints)}\n"
            f"Return ONLY a JSON array of {target_rows} objects."
        )
        raw = await self.ainvoke_text(sys_prompt, usr_prompt, fallback="", state=state)
        if not raw:
            return None
        try:
            import re
            text = raw.strip()
            m_arr = re.search(r"(\[\s*\{.*\}\s*\])", text, re.DOTALL)
            if m_arr:
                text = m_arr.group(1)
            records = json.loads(text)
            if not isinstance(records, list) or len(records) != target_rows:
                return None
            df = pd.DataFrame(records, columns=columns)
            check = validate_synthetic_dataframe(df, target_rows, columns, field_constraints)
            if check["passed"]:
                self.record_log(state, f"LLM synthesized {len(df)} records passing all validation checks.")
                return df
            self.record_log(state, f"LLM output failed validation ({check['critical_failures']}); falling back.")
        except Exception as exc:
            self.record_log(state, f"Could not parse LLM JSON records ({exc}); falling back.")
        return None


generation_agent = GenerationAgent()
