"""Central configuration and capability detection.

All paths and credentials live here. The rest of the system asks ``config``
whether an LLM or Neo4J is actually available and degrades gracefully when
they are not.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root (this file is <root>/src/config.py).
ROOT_DIR = Path(__file__).resolve().parent.parent


class LLMProvider(str, Enum):
    ANTHROPIC = "anthropic"
    LMSTUDIO = "lmstudio"
    MOCK = "mock"


class EmbeddingProvider(str, Enum):
    # Note: Anthropic has no first-party embeddings endpoint (Voyage AI is the
    # recommended hosted option). We support a local deterministic embedder and
    # LM Studio's OpenAI-compatible /v1/embeddings.
    LOCAL = "local"
    LMSTUDIO = "lmstudio"


class Settings(BaseSettings):
    """Environment-driven settings, loaded from ``.env`` when present."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM ---------------------------------------------------------------
    llm_provider: LLMProvider = Field(default=LLMProvider.MOCK, alias="LLM_PROVIDER")

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-sonnet-4-6", alias="ANTHROPIC_MODEL")

    lmstudio_base_url: str = Field(default="http://localhost:1234/v1", alias="LMSTUDIO_BASE_URL")
    lmstudio_model: str = Field(default="local-model", alias="LMSTUDIO_MODEL")
    lmstudio_api_key: str = Field(default="lm-studio", alias="LMSTUDIO_API_KEY")

    # --- Embeddings / vector search ---------------------------------------
    embedding_provider: EmbeddingProvider = Field(
        default=EmbeddingProvider.LOCAL, alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(default="text-embedding-model", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=256, alias="EMBEDDING_DIM")  # local embedder only
    vector_similarity_threshold: float = Field(
        default=0.5, alias="VECTOR_SIMILARITY_THRESHOLD")

    # --- Neo4J -------------------------------------------------------------
    neo4j_uri: str = Field(default="", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="", alias="NEO4J_PASSWORD")

    # --- Paths -------------------------------------------------------------
    @property
    def data_dir(self) -> Path:
        return ROOT_DIR / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def extracted_dir(self) -> Path:
        return self.data_dir / "extracted"

    @property
    def approved_dir(self) -> Path:
        return self.data_dir / "approved"

    @property
    def feedback_dir(self) -> Path:
        return self.data_dir / "feedback"

    @property
    def pending_dir(self) -> Path:
        return self.data_dir / "pending"

    @property
    def pending_extracted_dir(self) -> Path:
        """Validated-but-untrusted extractions awaiting human approval."""
        return self.pending_dir / "extracted"

    @property
    def pending_errors_dir(self) -> Path:
        """Extractions that failed validation (kept for inspection)."""
        return self.pending_dir / "errors"

    @property
    def prompts_dir(self) -> Path:
        return ROOT_DIR / "prompts"

    @property
    def logs_dir(self) -> Path:
        return ROOT_DIR / "logs"

    @property
    def review_queue_path(self) -> Path:
        return self.data_dir / "review_queue.jsonl"

    @property
    def ingestion_log_path(self) -> Path:
        return self.logs_dir / "ingestion_log.jsonl"

    @property
    def feedback_log_path(self) -> Path:
        return self.logs_dir / "feedback_log.jsonl"

    # --- Capability checks -------------------------------------------------
    def effective_llm_provider(self) -> LLMProvider:
        """Resolve the provider, downgrading to mock if it isn't usable."""
        if self.llm_provider == LLMProvider.ANTHROPIC and not self.anthropic_api_key:
            return LLMProvider.MOCK
        if self.llm_provider == LLMProvider.LMSTUDIO and not self.lmstudio_base_url:
            return LLMProvider.MOCK
        return self.llm_provider

    def has_llm(self) -> bool:
        return self.effective_llm_provider() != LLMProvider.MOCK

    def effective_embedding_provider(self) -> EmbeddingProvider:
        """Resolve the embedding provider, downgrading to local if unusable."""
        if self.embedding_provider == EmbeddingProvider.LMSTUDIO and not self.lmstudio_base_url:
            return EmbeddingProvider.LOCAL
        return self.embedding_provider

    def has_neo4j(self) -> bool:
        return bool(self.neo4j_uri)

    def ensure_dirs(self) -> None:
        """Create the working directories if they don't exist yet."""
        for path in (
            self.raw_dir, self.extracted_dir, self.approved_dir,
            self.feedback_dir, self.pending_extracted_dir,
            self.pending_errors_dir, self.logs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
