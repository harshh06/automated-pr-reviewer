"""
config.py
Loads environment variables once and holds app-wide settings.

Which file is loaded is chosen by ENV_FILE (default: backend/.env):
    ENV_FILE=.env.dev uvicorn app.main:app ...
Variables already set in the environment (e.g. Cloud Run env vars) win over
the file. Import this module before reading os.environ anywhere.
"""
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent

_env_file = Path(os.getenv("ENV_FILE", ".env"))
if not _env_file.is_absolute():
    _env_file = BACKEND_DIR / _env_file
load_dotenv(_env_file)

APP_ENV = os.getenv("APP_ENV", "prod")
OWNER_USERNAME = os.getenv("OWNER_USERNAME", "harshh06")  # bypasses quota and PR size limits
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "pr-reviewer")
PROD_PINECONE_INDEX = "pr-reviewer"

_LOCAL_REDIS_HOSTS = {"localhost", "127.0.0.1", "redis"}


def assert_safe_redis_url(url: str) -> None:
    """In dev, refuse any Redis that isn't local, so a local worker can never
    consume jobs from the production queue."""
    host = urlparse(url).hostname
    if APP_ENV == "dev" and host not in _LOCAL_REDIS_HOSTS:
        raise RuntimeError(
            f"APP_ENV=dev but REDIS_URL points at '{host}'. "
            "Dev must use the local Redis from docker-compose."
        )


def assert_safe_pinecone_index(name: str) -> None:
    """In dev, refuse the production index so local tests never write into it."""
    if APP_ENV == "dev" and name == PROD_PINECONE_INDEX:
        raise RuntimeError(
            f"APP_ENV=dev but PINECONE_INDEX is the production index '{name}'. "
            "Set PINECONE_INDEX=pr-reviewer-dev in .env.dev."
        )
