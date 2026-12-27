# System Capability, Constraints, and Isolation Report

**Assessment scope:** local Synthetic Data Intelligence Agent prototype  
**Implementation follow-up:** local bearer-token protection, explicit bounds, fail-closed constraint parsing, output isolation, and privacy-output blocking  
**Rerun date:** 2026-12-26  
**Important:** these are single-run local observations using synthetic fixtures. They are not benchmarks or production guarantees.

## Executive summary

| Area | Current status |
|---|---|
| Small/medium/large local generation | Re-tested after hardening: 100, 10,000, and 100,000 row single-table jobs all completed with `pass`, exact row counts, passing privacy gate, and requested age/salary bounds. |
| Prompt constraint parsing | Field-specific ranges are parsed per column; ambiguous multi-field ranges stop with an explicit error instead of being silently applied. The discovered age/salary counterexample now has a focused regression test. |
| Generation bound | Direct API and natural-language targets above `MAX_GENERATION_ROWS` are rejected. The generator also checks its final target before work begins. |
| Dataset bounds | Upload bytes, pasted-data bytes, inspected row count, and inspected column count have configured limits. Row/column limits are checked after parsing, so they are not a complete memory-admission control. |
| API access | All session, dataset, generation, evaluation, and validation routes require the configured bearer token. A single token maps to one configured owner; this is a local single-owner boundary, not a multi-tenant identity system. |
| Job artifact isolation | Generation uses a job-specific graph thread/output directory; regression coverage verifies two jobs do not overwrite each other's CSV. |
| Privacy behavior | Exact source-row overlap or reuse of values in source columns heuristically detected as identifiers blocks output and removes generated artifacts. Generated PII-like fields without source overlap are allowed with a warning. This is not anonymization. |
| Persistence / operations | Sessions, datasets, jobs, and graph checkpoints remain process-local. Restart-safe jobs, multi-worker shared state, concurrent-load capacity, and production deployment are not established. |

## Assessment method and evidence

The rerun used a synthetic 250-row/five-column employee CSV, authenticated requests through the actual FastAPI app, and deterministic local fallback mode. Gemini, MCP, and LangSmith tracing were disabled; files were directed to a temporary directory, and no real personal data was used. Each timing is wall-clock time from `/generation/start` through a completed job status, including app workflow and evaluation. Output bytes below are for `synthetic.csv` only, not the accompanying JSON/spec files.

| Case | Requested / actual rows | Wall-clock | CSV bytes | Report / measured constraints |
|---|---:|---:|---:|---|
| Small | 100 / 100 | 10.578 s | 3,525 | `pass`, privacy pass, 0 exact-row overlaps; age 22-55; salary 25,884-149,323 |
| Medium | 10,000 / 10,000 | 7.031 s | 348,683 | `pass`, privacy pass, 0 exact-row overlaps; age 22-55; salary 25,005-149,996 |
| Large | 100,000 / 100,000 | 6.175 s | 3,576,233 | `pass`, privacy pass, 0 exact-row overlaps; age 22-55; salary 25,001-149,999 |

These are individual local runs, not a scaling curve: the first small run includes cold-start/import overhead, and output sizes/timings are not directly comparable with the earlier figures because the rerun measured full authenticated API wall-clock and CSV bytes only, with a different fixture. No peak-memory sampling, sustained load, simultaneous jobs, large-input parsing stress, external-model generation, or crash/restart testing was done. The 100,001-row approval pause was also rechecked and remains a workflow interrupt before the generator runs; it is separate from the configured hard maximum.

Additional rechecks on this version:

- Standalone validation of a synthetic four-row dataset returned `REJECT`, with two invalid records and three specific violations (age, salary, department).
- A 100,001-row request paused for approval; the generator had not run at the pause.
- A Customers/Orders foreign-key request returned `UNSUPPORTED`; the generator had not run.
- A `1,000,001`-row prompt is rejected by the focused API regression test; comma-grouped counts are covered.
- The hardening regression suite (`backend/tests/test_hardening.py`) covers bearer auth, owner checks, byte/shape limits, row limits, field-to-range binding, fail-closed ambiguity and invalid specifications, source-identifier output blocking, synthetic PII warnings, and separate job output paths. Latest targeted run: **15 passed**. This is focused regression evidence, not a complete system or load test.

## Real-life workload analogues

These are examples of what the tested path can support, not guarantees about production use.

### Small: 100-row QA/seed dataset

**Observed on rerun:** 100 rows completed in 10.578 seconds, with a successful evaluation and requested numeric bounds respected.

**Handled:** ingesting a small CSV; profiling its schema; generating to the exact target count; enforcing the clear age/salary ranges; and returning a report.

**Not established:** statistical equivalence, realistic edge cases, uniqueness unless explicitly validated, anonymity, durability, and performance under other users or machines. The result came from deterministic resampling/jitter rather than a full production SDV service path.

### Medium: 10,000-row staging fixture

**Observed on rerun:** 10,000 rows completed in 7.031 seconds; the CSV was about 349 KB.

**Handled:** The same single-table deterministic path and explicit checks completed at this row count on the test machine.

**Not established:** peak memory, sustained throughput, parallel generation, multi-process operation, or realistic source-file ingestion cost. Avoid extrapolating the one-run timing.

### Large: 100,000-row batch

**Observed on rerun:** 100,000 rows completed in 6.175 seconds; the CSV was about 3.58 MB. Exactly 100,000 rows did not require approval.

**Handled:** Generation, deterministic evaluation, privacy scanning, and reporting completed for this fixture; the requested age and salary ranges held and the exact-row overlap check found no matches.

**Not established:** The maximum supported production batch, memory ceiling, cancellation/recovery, concurrency, or external synthesizer throughput. Requests greater than the configured maximum are now rejected, but that maximum is a product-level guardrail, not a capacity certification. Requests greater than the planner's approval threshold may still require approval.

## Constraint handling

### Correctly scoped field ranges

The former bug was reproduced with a one-line request equivalent to “age between 22 and 55 and salary between 25000 and 150000”: the old parser applied 22-55 to both fields and could still report a pass after producing an invalid salary.

The parser now segments a multi-field line at explicit field mentions and associates each range with its field. A regression test verifies the age range is 22-55 and salary range is 25,000-150,000.

### Ambiguous constraints

If one range mentions multiple fields but cannot be safely assigned to each field, the requirement stage returns an explicit error and stops the graph before planning/generation. It no longer proceeds with a silently mis-scoped range or an implicit default. Users can state each field rule separately to make intent clear.

### Row targets and data limits

- `MAX_GENERATION_ROWS` defaults to 1,000,000. API targets above it return an explicit 422 response; the generator also checks that the target is within `1..MAX_GENERATION_ROWS`.
- `MAX_UPLOAD_BYTES` defaults to 25 MiB, and `MAX_PROMPT_BYTES` defaults to 64 KiB.
- `MAX_INPUT_ROWS` defaults to 1,000,000 and `MAX_INPUT_COLUMNS` to 500.
- Upload and paste bytes are bounded. Input dimensions are inspected after the parser reads the content; therefore these settings do not guarantee low peak memory for malformed or adversarial inputs.
- Planner approval above its configured threshold is separate from the hard maximum. Approval is not a substitute for capacity planning.

## Authentication and isolation

### What is enforced

- API routes for sessions, datasets, generation jobs, evaluation lookups, and standalone validation require a bearer token. Missing/invalid credentials are rejected. If `API_ACCESS_TOKEN` is unset, these routes return a configuration error rather than accepting anonymous access.
- The token resolves to one configured `API_OWNER_ID`. Sessions, datasets, validations, and jobs are checked against that owner/session relationship. A caller cannot select an arbitrary owner by submitting a user ID.
- Job preview/download are denied unless the final report allows output and its privacy check passed.
- Each job receives its own LangGraph thread ID and output directory. The regression test executes two jobs in the same process and verifies the first artifact retains its own contents.
- Browser requests use the in-memory token header, authenticated polling instead of native unauthenticated `EventSource`, and authenticated fetch/blob downloads. The page clears the token when disconnecting and does not persist it to browser storage.
- CORS uses configured origins and does not allow credentials. CORS is not an authorization control.

### What remains limited

- This is a **single shared-token, single-owner local prototype**. Anyone holding that token has the same access. It does not provide per-user accounts, role-based permissions, token rotation/revocation, or multi-tenant separation.
- Session/dataset/job registries and LangGraph checkpoints are in-memory. Restarting loses registry and job state; multiple worker processes do not share these registries.
- Files are stored on local disk. Encryption at rest, retention, deletion lifecycle, filesystem-level per-user permissions, and durable recovery are not implemented.
- Keep the service on a trusted local machine/network. Do not expose it publicly or use it for regulated/confidential data based on bearer auth alone.

## Privacy policy and limitations

The privacy node checks for exact output-row overlap against source rows and checks generated values in source fields detected by name heuristics as identifiers (for example email, SSN, phone, or name). Any detected overlap marks privacy as failed, marks the evaluation as failed, clears the generation path from the job result, removes output files beneath the configured generated-data root, and prevents preview/download.

PII-like generated columns such as `email` may still be allowed when no source identifier/exact-row overlap is found; the report carries a warning that heuristic detection does not prove anonymity. This behavior matches the selected policy: block source-like direct leakage, allow generated fake PII with a warning.

This is not differential privacy, anonymization, or a formal re-identification test. Name-based detection can miss sensitive fields or flag benign ones. Exact-value matching can block a legitimate coincidental synthetic value. The deterministic source-based generator may initially sample source values; the privacy gate blocks known overlaps after generation, but this design is not equivalent to a privacy-preserving synthesis algorithm.

If Gemini, LangSmith tracing, or other external integrations are enabled, provider data handling must be reviewed separately. The local bearer token and output gate do not prevent source data from being transmitted to configured external services.

## What is unsupported or unverified

- Multi-table synthesis and foreign-key/referential-integrity generation remain unsupported; an earlier Customers/Orders scenario was rejected before generation.
- No production deployment, high-concurrency stress test, multi-worker validation, durable persistence, restart recovery, peak-memory profiling, or actual SDV/MCP/LLM capacity test was performed.
- A passing quality report means only that the implemented checks passed. It is not proof of semantic correctness, statistical fidelity, uniqueness, legal compliance, or anonymity.

## Local setup

Copy `backend/.env.example` to `.env`, generate a long random `API_ACCESS_TOKEN`, and configure `ALLOWED_ORIGINS` for the exact UI origin. Start the backend, open its local UI, enter the token, and connect. Keep the token secret and avoid serving it over an untrusted network. See the [README](../README.md) for the local workflow.

## Render demo readiness

The repo now includes a single-service Render Blueprint (`render.yaml`), root-context Docker setup (`backend/Dockerfile`), a reduced demo runtime dependency list (`backend/requirements-render.txt`), and a [Render deployment runbook](DEPLOY_ON_RENDER.md). FastAPI serves the frontend and API on the same origin; the container honors Render's injected `PORT` and exposes `/health`. The Blueprint requires a secret `API_ACCESS_TOKEN`, disables tracing/MCP by default, and sets demo-oriented input/output caps.

A Render-style local API smoke test passed: UI served at `/`, health check returned `ok`, sample records ingested, 20 records generated with report decision `pass` and privacy pass, then preview and CSV download succeeded. The Blueprint YAML parsed and the hardening suite passed. Docker was unavailable in the local environment, so the container image itself and an actual Render deploy have **not** been built or verified here. Free-tier sleep, ephemeral files, in-memory state, and possible memory pressure remain; this deployment is for disposable demos with fake data only.

## Implementation and regression references

- Auth: `backend/app/security.py`; session ownership: `backend/app/api/sessions.py`.
- Dataset bounds and ownership: `backend/app/api/datasets.py`.
- Generation bounds, job ownership, and artifact delivery: `backend/app/api/generation.py`.
- Render demo configuration and setup: `render.yaml`, `backend/Dockerfile`, and `docs/DEPLOY_ON_RENDER.md`.
- Deterministic constraint parser and validator: `backend/app/tools/constraints.py`.
- Privacy gate: `backend/app/graph/nodes.py`.
- Focused hardening and Render-style smoke tests: `backend/tests/test_hardening.py` and `backend/tests/test_render_smoke.py`.
- Local configuration: `backend/app/config.py` and `backend/.env.example`.
