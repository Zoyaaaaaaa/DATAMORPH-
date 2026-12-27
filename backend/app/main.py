"""FastAPI application entry point."""

import logging
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from app.api import sessions, datasets, generation, evaluations, validation
from app.config import settings
from app.graph.workflow import build_graph_in_memory

# Enable LangSmith tracing globally
if settings.LANGCHAIN_TRACING_V2 and settings.LANGCHAIN_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
    os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
    logging.info("LangSmith tracing enabled")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build graph once at startup for reuse across requests
    app.state.graph = build_graph_in_memory()
    logging.info("LangGraph built and cached in app.state")
    yield
    # Cleanup if needed
    if hasattr(app.state, "graph"):
        del app.state.graph


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(sessions.router)
app.include_router(datasets.router)
app.include_router(generation.router)
app.include_router(evaluations.router)
app.include_router(validation.router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": settings.APP_NAME, "version": settings.APP_VERSION}


# Serve frontend if built
# In Docker: frontend is at /app/frontend, locally at project root
frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
if not frontend_dir.exists():
    # Fallback for Docker build where frontend is at /app/frontend
    frontend_dir = Path("/app/frontend")
if frontend_dir.exists():
    app.mount("/ui", StaticFiles(directory=str(frontend_dir), html=True), name="ui")


@app.get("/")
async def root():
    index_file = frontend_dir / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "Synthetic Data Intelligence Agent API", "docs": "/docs", "ui": "/ui"}
