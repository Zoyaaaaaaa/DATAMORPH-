"""Application configuration using pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings

# Resolve the existing SDV MCP server path relative to this project
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SDV_MCP_DIR = Path(
    r"C:\Users\Os\Documents\PP\MCP\svd-mcp"
)


class Settings(BaseSettings):
    # --- Application ---
    APP_NAME: str = "Synthetic Data Intelligence Agent"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False
    SECRET_KEY: str = Field(default="dev-secret-change-in-production")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7
    API_ACCESS_TOKEN: str = Field(default="")
    API_OWNER_ID: str = Field(default="local")
    ALLOWED_ORIGINS: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]
    )

    # --- LLM (Gemini) ---
    GEMINI_API_KEY: str = Field(default="")
    GEMINI_MODEL: str = Field(default="gemini-2.5-flash")
    GEMINI_TEMPERATURE: float = Field(default=0.2)
    GEMINI_MAX_TOKENS: int = Field(default=4096)

    # --- LangSmith (observability) ---
    LANGCHAIN_TRACING_V2: bool = Field(default=True)
    LANGCHAIN_ENDPOINT: str = Field(default="https://api.smith.langchain.com")
    LANGCHAIN_API_KEY: str = Field(default="")
    LANGCHAIN_PROJECT: str = Field(default="synthetic-data-intelligence")

    # --- Database (PostgreSQL) ---
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://sdi:sdi@localhost:5432/sdi"
    )
    DATABASE_SYNC_URL: str = Field(
        default="postgresql+psycopg2://sdi:sdi@localhost:5432/sdi"
    )

    # --- Redis ---
    REDIS_URL: str = Field(default="redis://localhost:6379/0")

    # --- Object Storage (S3 / MinIO) ---
    S3_ENDPOINT: str = Field(default="http://localhost:9000")
    S3_ACCESS_KEY: str = Field(default="minioadmin")
    S3_SECRET_KEY: str = Field(default="minioadmin")
    S3_BUCKET: str = Field(default="synthetic-data")
    S3_REGION: str = Field(default="us-east-1")

    # --- SDV MCP Server ---
    SDV_MCP_SERVER_DIR: str = Field(default=str(SDV_MCP_DIR))
    SDV_MCP_SERVER_COMMAND: str = Field(default="uv")
    SDV_MCP_TRANSPORT: str = Field(default="stdio")
    ENABLE_MCP: bool = Field(default=False)

    # --- Storage paths ---
    UPLOAD_DIR: Path = Field(default=PROJECT_ROOT / "uploads")
    SYNTHETIC_DATA_DIR: Path = Field(default=PROJECT_ROOT / "synthetic_data")
    EVALUATION_PLOTS_DIR: Path = Field(default=PROJECT_ROOT / "evaluation_plots")

    # --- Generation limits ---
    MAX_GENERATION_ROWS: int = Field(default=1_000_000)
    MAX_UPLOAD_BYTES: int = Field(default=25 * 1024 * 1024)
    MAX_INPUT_ROWS: int = Field(default=1_000_000)
    MAX_INPUT_COLUMNS: int = Field(default=500)
    MAX_PROMPT_BYTES: int = Field(default=64 * 1024)
    MAX_ITERATIONS: int = Field(default=5)
    TOOL_CALL_BUDGET: int = Field(default=50)
    QUALITY_THRESHOLD: float = Field(default=0.80)

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

# Ensure directories exist
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.SYNTHETIC_DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.EVALUATION_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
