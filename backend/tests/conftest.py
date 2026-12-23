"""
Runs before any test module is imported. Points ENV_FILE at a file that doesn't
exist, so tests never load real keys from .env and never reach production
services (Pinecone, Redis, GitHub, Gemini). Tests mock what they need.
"""
import os

os.environ["ENV_FILE"] = os.path.join(os.path.dirname(__file__), "no-such.env")
os.environ["APP_ENV"] = "test"
for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "PINECONE_API_KEY", "GITHUB_TOKEN", "REDIS_URL"):
    os.environ.pop(key, None)
