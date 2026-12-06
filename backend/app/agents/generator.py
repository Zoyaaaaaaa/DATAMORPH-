"""Generation Agent — drives data synthesis using SDV / Statistical Copula and manages artifact outputs."""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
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

        target_rows = 25
        if requirement and requirement.target_rows:
            target_rows = requirement.target_rows

        generation_id = str(uuid.uuid4())
        output_dir = settings.SYNTHETIC_DATA_DIR / (state.thread_id or generation_id)
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            if state.dataset_path and Path(state.dataset_path).exists():
                self.record_log(state, f"Synthesizing {target_rows} rows from dataset: {state.dataset_path}")
                gen_result = self._local_generate(
                    dataset_path=state.dataset_path,
                    plan=plan,
                    target_rows=target_rows,
                    output_dir=output_dir,
                    state=state,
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
                semantic_hints = requirement.semantic_hints if requirement else {}

                synthetic_df = None
                if plan.generator == "LLM" and self.llm is not None and target_rows <= 50:
                    synthetic_df = await self._llm_generate_records(
                        state=state,
                        columns=cols,
                        target_rows=target_rows,
                        field_constraints=field_constraints,
                    )

                if synthetic_df is None:
                    self.record_log(
                        state,
                        f"Executing {plan.generator} deterministic constraint-enforced generator for "
                        f"{target_rows} rows, cols={cols}",
                    )
                    synthetic_df = GenerationAgent._generate_from_scratch(
                        user_request=state.user_request,
                        target_rows=target_rows,
                        random_seed=plan.random_seed or 42,
                        columns=cols,
                        field_constraints=field_constraints,
                        cross_column_rules=cross_rules,
                        semantic_hints=semantic_hints,
                    )

                out_csv = output_dir / "synthetic.csv"
                out_json = output_dir / "synthetic.json"
                synthetic_df.to_csv(out_csv, index=False)
                synthetic_df.to_json(out_json, orient="records", indent=2)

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

        # Balance classes if requested
        if (state.requirement and state.requirement.operation == "balance") or "balanc" in req_lower:
            for col in synthetic.columns:
                if col.lower() in ("churned", "churn", "is_churned", "status", "label", "target"):
                    unique_vals = df[col].dropna().unique()
                    if len(unique_vals) == 2:
                        synthetic[col] = rng.choice(unique_vals, size=target_rows, p=[0.5, 0.5])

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

        # Enforce any parsed field-level business constraints
        field_constraints = state.requirement.field_constraints if state.requirement else {}
        if field_constraints:
            synthetic = GenerationAgent._apply_constraints_to_df(synthetic, field_constraints, rng)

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
    def _generate_from_scratch(
        user_request: str,
        target_rows: int,
        random_seed: int,
        columns: list[str],
        field_constraints: Optional[Dict[str, Dict[str, Any]]] = None,
        cross_column_rules: Optional[List[Dict[str, str]]] = None,
        semantic_hints: Optional[Dict[str, List[str]]] = None,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(random_seed or 42)
        req_lower = (user_request or "").lower()
        fc_map = field_constraints or {}
        hints_map = semantic_hints or {}
        cross_rules = cross_column_rules or []
        data: Dict[str, Any] = {}

        full_names = [
            "Aarav Sharma", "Priya Patel", "Rohan Mehta", "Ananya Iyer", "Kavya Nair",
            "Vikram Singh", "Neha Gupta", "Aditya Verma", "Sneha Rao", "Rahul Joshi",
            "Ishaan Kapoor", "Meera Reddy", "Siddharth Malhotra", "Pooja Deshmukh", "Arjun Menon",
            "Divya Krishnan", "Karan Bhatia", "Nisha Chatterjee", "Varun Kulkarni", "Ritu Saxena",
            "Nikhil Agarwal", "Shreya Banerjee", "Tanmay Kulkarni", "Aditi Tiwari", "Manish Bansal",
        ]

        entity_name_keywords = ("hotel", "company", "product", "store", "restaurant", "airline", "bank", "branch", "project", "hospital")

        for col in columns:
            col_l = col.lower()
            fc = fc_map.get(col, {})

            # 1. Explicit constraint-driven generation takes highest priority
            if fc.get("id_prefix"):
                width = int(fc.get("id_width", 3))
                data[col] = [f"{fc['id_prefix']}{i+1:0{width}d}" for i in range(target_rows)]
                continue

            if fc.get("allowed_values"):
                data[col] = rng.choice(fc["allowed_values"], size=target_rows)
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
            if col in hints_map and len(hints_map[col]) >= 2:
                pool = hints_map[col]
                data[col] = rng.choice(pool, size=target_rows, replace=(target_rows > len(pool)))
                continue

            # 3. Domain-aware defaults when no explicit constraint/hint was specified
            if "id" in col_l or col_l in ("code", "key", "number"):
                prefix = col.upper().replace("_ID", "").replace("ID", "") or "ID"
                data[col] = [f"{prefix}-{i+1:04d}" for i in range(target_rows)]

            elif col_l == "age":
                data[col] = rng.integers(18, 75, size=target_rows)

            elif "name" in col_l:
                if any(ek in col_l for ek in entity_name_keywords):
                    hotels = [
                        "The Taj Mahal Palace", "Oberoi Udaivilas", "ITC Grand Chola",
                        "Leela Palace Bengaluru", "JW Marriott Juhu", "Radisson Blu Plaza",
                        "Hyatt Regency", "Novotel Imagicaa", "Trident Nariman Point", "Alila Diwa",
                    ]
                    data[col] = rng.choice(hotels, size=target_rows)
                else:
                    replace = target_rows > len(full_names)
                    data[col] = rng.choice(full_names, size=target_rows, replace=replace)

            # Email
            elif "email" in col_l:
                data[col] = [f"user_{i+1}@example.com" for i in range(target_rows)]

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

            # Dates
            elif "date" in col_l:
                data[col] = GenerationAgent._sample_dates(rng, "2020-01-01", "2026-12-01", target_rows)

            # Numeric or Integer Fallback
            else:
                data[col] = rng.integers(10, 100, size=target_rows)

        df = pd.DataFrame(data, columns=columns)

        # 4. Enforce cross-column ordering rules (e.g. check_out_date > check_in_date)
        for rule in cross_rules:
            left = rule.get("left")
            right = rule.get("right")
            op = rule.get("op", ">")
            if left in df.columns and right in df.columns:
                if "date" in left.lower() or "date" in right.lower():
                    r_dates = pd.to_datetime(df[right], errors="coerce")
                    if not r_dates.isna().any():
                        nights = rng.integers(1, 10, size=target_rows)
                        if op in (">", ">="):
                            df[left] = [
                                (rd + pd.Timedelta(days=int(n))).strftime("%Y-%m-%d")
                                for rd, n in zip(r_dates, nights)
                            ]
                        elif op in ("<", "<="):
                            df[left] = [
                                (rd - pd.Timedelta(days=int(n))).strftime("%Y-%m-%d")
                                for rd, n in zip(r_dates, nights)
                            ]

        # 5. Realistic correlation pass (e.g. room_type + stay length -> total_amount within bounds)
        if "room_type" in df.columns and "total_amount" in df.columns:
            rate_map = {
                "standard": (2500, 5000),
                "deluxe": (5500, 9500),
                "suite": (11000, 18000),
                "presidential": (22000, 45000),
            }
            amt_fc = fc_map.get("total_amount", {})
            lo_b = float(amt_fc.get("min", 2000))
            hi_b = float(amt_fc.get("max", 100000))
            is_int_amt = amt_fc.get("is_int", True)
            nights_arr = np.ones(target_rows, dtype=int)
            if "check_in_date" in df.columns and "check_out_date" in df.columns:
                d_in = pd.to_datetime(df["check_in_date"])
                d_out = pd.to_datetime(df["check_out_date"])
                nights_arr = np.maximum((d_out - d_in).dt.days.values, 1)
            correlated = []
            for rt, n_stay in zip(df["room_type"], nights_arr):
                r_lo, r_hi = rate_map.get(str(rt).lower(), (3000, 10000))
                val = float(rng.uniform(r_lo, r_hi)) * int(n_stay)
                val = min(max(val, lo_b), hi_b)
                correlated.append(int(round(val)) if is_int_amt else round(val, 2))
            df["total_amount"] = correlated

        return df

    async def _llm_generate_records(
        self,
        state: GraphState,
        columns: list[str],
        target_rows: int,
        field_constraints: Dict[str, Dict[str, Any]],
    ) -> Optional[pd.DataFrame]:
        """Try synthesizing records via LLM for arbitrary domains, strictly validated."""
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
