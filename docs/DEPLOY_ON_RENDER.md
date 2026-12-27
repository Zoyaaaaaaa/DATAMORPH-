# Deploy the demo on Render

This repository is configured as a **single Docker web service**: FastAPI serves the UI and API on the same origin. The Render Blueprint is `render.yaml`; the Dockerfile builds from the repository root so it includes both `backend/app` and `frontend`. It installs the smaller runtime dependency set in `backend/requirements-render.txt`; local, database, SDV/MCP integrations and DeepEval tooling are not required for the deterministic demo.

## What this deployment is for

Use the free Render service to show the product with the bundled sample customer data or other disposable synthetic fixtures. It is not a production or confidential-data deployment:

- The service uses one shared bearer token and one owner.
- Session/job indexes and checkpoints are kept in process memory.
- Uploaded and generated files use the local container filesystem.
- Render Free services can sleep when idle and local changes are lost on restart, spin-down, or redeploy. A demo may need a cold start, and prior sessions/results may disappear.
- The Blueprint limits generation to 10,000 rows and uploads to 5 MiB to reduce risk on a small free instance.
- Gemini, MCP, and LangSmith tracing are off by default. The application uses its deterministic local fallback unless you separately configure a model provider.
- Do not upload real customer, employee, health, financial, or otherwise confidential data.

## Deploy steps

1. Push this repository to a Git provider connected to Render.
2. In Render, choose **New → Blueprint** and select the repository. Render will read `render.yaml`, build the Docker image, and create the free web service.
3. When prompted, set `API_ACCESS_TOKEN` to a new random value. Generate one locally, for example:

   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

   Paste the value into Render's secret field. Do not commit it or put it in `render.yaml`.
4. Wait for the deploy and confirm the Render health check passes at `/health`.
5. Open the service's HTTPS URL, enter the token in the header, and click **Connect**. The browser keeps the token only in page memory.
6. Click **Load 20 Customer Records (Sample Data)**, then enter a clear single-table request such as:

   > Generate exactly 100 synthetic customer records. Age between 18 and 65. Monthly spend between 500 and 30000.

7. Wait for the job to complete. Confirm the results table, report tab, privacy status, and CSV/JSON download. The free deployment is disposable: reloading, sleeping, or redeploying can remove its in-memory session and output.

## Troubleshooting

- **Health check fails:** inspect Render deploy/runtime logs. The container runs one Uvicorn worker on Render's injected `PORT`; do not override the start command with a fixed local port.
- **UI appears but API says token missing/invalid:** set `API_ACCESS_TOKEN` in Render's environment and redeploy/restart, then reconnect with the same token.
- **Out of memory or restart during a large run:** try a small demo (100-1,000 rows). Free-tier memory is limited; the 10,000-row cap is a guardrail, not a promise that every workload fits.
- **CORS:** the UI and API are same-origin in this setup, so no additional allowed origin is needed. If you host the UI elsewhere, configure the exact origin in `ALLOWED_ORIGINS`.
- **Files or session disappear:** this is expected with process-local state and Render's ephemeral free filesystem. Do not use this setup when data or reports must survive.

## Local production-container check

From the repository root, build and run the same image shape used by Render:

```powershell
docker build -f backend/Dockerfile -t synthetic-data-intelligence-demo .
docker run --rm -p 10000:10000 -e PORT=10000 -e API_ACCESS_TOKEN=local-demo-token -e LANGCHAIN_TRACING_V2=false -e ENABLE_MCP=false synthetic-data-intelligence-demo
```

Open `http://localhost:10000`, connect with `local-demo-token`, then use the bundled sample records. This check is optional if Docker is not installed locally.

The automated app-level demo check is `backend/tests/test_render_smoke.py`; it verifies the served UI and health route, sample-data ingestion, generation/report success, preview, and CSV download without requiring a deployed Render service.
