# DataMorph / Synthetic Data Intelligence Agent — Investor & Technical Overview

> **One-line pitch:** An autonomous, constraint-enforced multi-agent data engineering platform that turns plain English prompts or existing datasets into verified, privacy-safe synthetic datasets — and acts as an automated quality gate before any data is shipped, shared, or sold.

---

## 1. The Problem We Solve

Organizations across healthcare, fintech, hospitality, retail, and enterprise software face three bottlenecks when working with data:

1. **Blocked data sharing & monetization ("sale/exchange of data"):** Real customer, patient, and financial tables contain PII and regulated attributes that cannot be freely shared with partners, vendors, ML teams, or external buyers.
2. **Untrusted LLM generation:** Naive LLM prompts ("generate 10 employees") hallucinate columns, ignore counts, invent invalid categories, leak edge-case bugs, and never verify their own output.
3. **Slow data engineering cycles:** Writing custom Faker/SQL scripts for every new domain, rule set, or edge case takes days of engineering time.

**Our solution** separates **intent understanding (LLM)** from **mathematical/rule enforcement and auditing (deterministic Python + LangGraph)**. Every generated or ingested dataset is programmatically verified record-by-record before it ever reaches a user or buyer.

---

## 2. What the Platform Can Do Today

| Capability | How Users Use It | What Happens Under the Hood |
| :--- | :--- | :--- |
| **Zero-Shot Text-to-Dataset** | Type a plain-English spec with zero sample files (e.g., hotel bookings, HR payroll, patient vitals, loan applications). | Extracts exact row count, strict column schema, ID regex patterns, allowed enums, numeric/date ranges, and cross-column ordering rules (e.g., `check_out_date > check_in_date`), enriched with LLM semantic value pools. |
| **Seed-Based Synthesis & Augmentation** | Upload CSV, JSON, or Excel — or paste raw JSON/CSV directly. | Profiles distributions, types, and correlations, then synthesizes scaled datasets with multivariate statistical jitter, class balancing (e.g., `50/50` churn or fraud ratios), and enforced business rules. |
| **Standalone Data Quality Gatekeeping** | Submit any existing dataset + constraints to `POST /validation/start`. | Audits every row without modifying source data (`SHA-256` hash preserved) and without triggering generation, returning `PASS` / `REJECT` plus exact `record_id` violations. |
| **Honest Scope Guardrails** | Submit unsupported multi-table foreign-key schemas. | `capability_check` detects multi-table relational prompts early and returns a structured `UNSUPPORTED` report instead of hallucinating flattened or broken tables. |
| **One-Click Export & API Streaming** | Track execution via SSE / UI dashboard and export results. | Interactive web console with live node pipeline view, KPI scorecard, raw JSON audit report, and CSV / JSON downloads. |

---

## 3. How It Works (Multi-Agent LangGraph Architecture)

The platform executes a stateful, inspectable pipeline where each specialized agent leaves an audit trail (`execution_logs` + optional LangSmith tracing):

```text
User Prompt / Uploaded CSV-JSON-Excel
   │
   ▼
[1. Data Analyst Agent]        Profiles uploaded datasets OR extracts strict/inferred schemas from text
   │
   ▼
[2. Requirement Agent]         Parses row counts, field constraints, cross-column rules & LLM entity pools
   │
   ▼
[3. Capability Check]          Verifies single-table scope; blocks unsupported multi-table FK specs early
   │
   ▼
[4. Planner Agent]             Selects execution engine + checks scale threshold (>100k rows -> approval)
   │   ├── RuleBased          -> Pure-text requests with strict business/cross-column constraints
   │   ├── LLM                -> Open-ended small-batch synthesis (<=50 rows) with strict validation
   │   └── HMASynthesizer     -> Source-dataset synthesis (class balancing, jitter, schema fidelity)
   │
   ▼
[5. Generation Agent]          Produces synthetic.csv + synthetic.json artifacts
   │
   ▼
[6. Evaluation Agent]          Deterministically checks 100% of rows & rules -> pass / refine / fail
   │   └── (If violations & iteration < max_iterations=5 -> loops back to Refinement Agent)
   │
   ▼
[7. Privacy & Reporting Agent] Attaches quality scores, diversity metrics & full execution trace
```

### Why Combining LLM + Deterministic Engines Matters
- **LLM strength (Semantic Reasoning):** Interprets arbitrary business domains, suggests realistic entity names (e.g., hotel names vs. guest names), and structures unformatted requirements, with automatic model failover (`primary Gemini model -> gemini-2.5-flash -> deterministic fallback`).
- **Deterministic strength (Precision & Zero Hallucination):** Guarantees exact row counts, exact column names, regex-formatted IDs (`HTL001`), strict numeric/date intervals, zero nulls/duplicates, and realistic cross-column relationships (e.g., hotel `room_type` × stay nights driving `total_amount` within allowed bounds).

---

## 4. How We Verify Correctness (Never Self-Grading)

Investors and enterprise buyers need proof that the system catches errors rather than rubber-stamping its own outputs. Verification operates at **four independent layers**:

1. **Row-by-Row Deterministic Constraint Engine (`constraints.py`)**
   - Checks dataset non-emptiness, exact record count, exact column match (missing or extra/substituted columns fail immediately), non-null checks, uniqueness, ID regex format, categorical allowlists, date bounds, numeric min/max bounds, and cross-column comparisons (`>`, `<`, `>=`, `<=`).
   - Scoring is transparent: `quality_score = passed_checks / total_checks` (`1.0` only when 100% of structural and business checks pass), paired with a measured `Distribution Diversity (Realism)` score (`0.0–1.0`).
2. **Adversarial & Standalone Validation (`POST /validation/start`)**
   - Deliberately corrupted datasets (wrong age, invalid department `Legal`, over-budget salary, invalid room type `Penthouse`, duplicate IDs, `check_out_date < check_in_date`, null values, missing columns) are rejected with `REJECT` / `fail` and exact violating record IDs (`EMP002`, `EMP004`, `EMP008`, etc.).
3. **Immutability & Isolation Guarantees**
   - Standalone validation hashes input files before and after auditing (`SHA-256` unchanged) and never triggers data generation nodes.
4. **Full Auditability**
   - Every run outputs node-by-node latencies, model calls/failovers, check counts (`checks_passed / checks_total`), and critical failure reasons for compliance and debugging.

### Verified Benchmark Results (Current Release)
- **HR Employee Generation (10 records):** `14/14` constraint checks passed, `score=1.0`, `decision=pass`.
- **Unseen Domain — Hotel Bookings (15 records, 9 fields, cross-column date + pricing rules):** `15/15` valid rows, `score=1.0`, `Distribution Diversity=0.95`, `decision=pass`.
- **Adversarial Hotel Corruption Test (4 injected errors):** Rejected with `decision=fail`, `score=0.3182`, detecting all 4 violations.
- **Standalone Validation Test Suite:** `11/11` automated tests passing (range, enum, null, duplicate, missing columns, violation pinpointing, file integrity).
- **Capability Guardrail Suite:** `6/6` automated tests passing (single-table allowed; 2-table and 5-table foreign-key specs safely rejected as `UNSUPPORTED` without generation).
- **CSV Upload & Inline Paste E2E:** Verified 100-row CSV synthesis and 12-row JSON paste synthesis with CSV/JSON exports.

---

## 5. Scale of Data & Commercialization Value

### Data Scale & Performance Architecture
- **Configurable Volume:** Supports single-record prototypes up to **`1,000,000` rows** (`MAX_GENERATION_ROWS = 1,000,000`).
- **Cost & Compute Control:** Requests above **`100,000` rows** trigger an explicit human-in-the-loop approval step before compute runs. Once the LLM parses rules (milliseconds for deterministic synthesis), Python/NumPy generation scales linearly in milliseconds rather than paying per-token LLM costs for thousands of rows.
- **Production Infrastructure Ready:** Includes Docker Compose definitions (`infra/docker-compose.yml`) for **PostgreSQL + pgvector** (persistent checkpoints/sessions), **Redis** (job queuing), and **MinIO / S3** (artifact storage), with zero-dependency in-memory fallbacks for rapid local demos.

### Commercial Value & Data Monetization ("Sale & Exchange of Data")
1. **Privacy-Safe Data Packaging:** Organizations can upload proprietary operational tables and produce synthetic twins that preserve statistical marginals and tier/spend correlations without exposing real customer records — enabling safe sharing with BI vendors, offshore QA teams, AI model trainers, and external data buyers.
2. **Certified Quality Manifest:** Every generated dataset ships with a machine-readable `final_report` (`schema_valid`, `quality_score`, `checks_passed`, `critical_failures`, diversity properties), functioning as a **Data Quality Certificate** alongside the CSV/JSON payload.
3. **Zero-Friction Customization:** Data product teams can generate domain-specific sample packs (healthcare, fintech loans, retail, hospitality) in seconds to showcase products, populate sandboxes, or test downstream ETL/ML pipelines before real customer data is available.

---

## 6. Current Scope & Roadmap

- **Shipping Today:** Single-table text-to-synthetic generation, CSV/JSON/Excel statistical synthesis, standalone dataset validation API, capability boundary detection, live web UI + SSE status streaming, and LangSmith observability hooks.
- **Next Expansion Milestone:** Full multi-table relational synthesis (foreign-key referential integrity across Customers -> Orders -> Payments via SDV `HMASynthesizer` + MCP tooling) and UI integration for standalone batch validation reports.
