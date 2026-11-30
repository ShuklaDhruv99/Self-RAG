from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    google_api_key: str
    gemini_model: str = "gemini-3.1-flash-lite"

    # Chat model provider: "groq" or "gemini". Embeddings always use Gemini.
    llm_provider: str = "groq"
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"
    groq_reasoning_effort: str = "low"  # gpt-oss reasoning tokens count against TPM/TPD
    judge_model: str = ""  # empty = same as groq_model; e.g. openai/gpt-oss-20b
    llm_calls_per_minute: int = 6  # free tier is 8K tokens/min, so only a few calls fit
    database_url: str

    # Embeddings
    gemini_embedding_model: str
    embedding_dim: int = 768

    # Vector store
    collection_name: str = "docs"

    # Chunking
    chunk_size: int = 400
    chunk_overlap: int = 60

    # Retrieval
    top_k: int = 4

    # Chat model calls: a hung call is cut off after this many seconds, then retried
    llm_timeout_s: float = 30
    llm_max_retries: int = 1

    # Self-RAG loop limits
    max_rewrites: int = 1
    max_generations: int = 2

    # Files
    data_dir: Path = PROJECT_ROOT / "data"

    @property
    def langchain_database_url(self) -> str:
        """URL in the form LangChain's PGVector expects (psycopg v3 driver)."""
        return self.database_url.replace("postgresql://", "postgresql+psycopg://", 1)


settings = Settings()
