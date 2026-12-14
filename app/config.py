"""Settings, read from environment variables (and an optional local .env file)."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str | None
    llm_model: str
    embedding_model: str  # empty string = dense retrieval disabled
    embedding_api_key: str
    embedding_base_url: str | None
    policies_dir: Path
    cache_dir: Path
    top_k: int
    rate_limit_per_minute: int  # 0 = no rate limit
    llm_timeout: float


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    env = os.environ

    api_key = env.get("LLM_API_KEY", "").strip()
    base_url = env.get("LLM_BASE_URL", "").strip() or None

    # Default embedding model only for the real OpenAI endpoint. Other providers
    # may not offer embeddings, so there we default to lexical (BM25) retrieval.
    if "EMBEDDING_MODEL" in env:
        embedding_model = env["EMBEDDING_MODEL"].strip()
    else:
        embedding_model = "text-embedding-3-small" if base_url is None else ""

    return Settings(
        api_key=api_key,
        base_url=base_url,
        llm_model=env.get("LLM_MODEL", "gpt-4o-mini").strip(),
        embedding_model=embedding_model,
        embedding_api_key=env.get("EMBEDDING_API_KEY", "").strip() or api_key,
        embedding_base_url=(env.get("EMBEDDING_BASE_URL", "").strip() or base_url),
        policies_dir=Path(env.get("POLICIES_DIR", str(ROOT / "policies"))),
        cache_dir=Path(env.get("CACHE_DIR", str(ROOT / ".cache"))),
        top_k=int(env.get("TOP_K", "10")),
        rate_limit_per_minute=int(env.get("RATE_LIMIT_PER_MINUTE", "0")),
        llm_timeout=float(env.get("LLM_TIMEOUT", "25")),
    )
