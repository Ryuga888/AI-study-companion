import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from current working directory or backend/ if present
load_dotenv()
_backend_env = Path(__file__).resolve().parent.parent / ".env"
if _backend_env.exists():
    load_dotenv(_backend_env, override=False)


def _as_bool(value: str, default: bool = False) -> bool:
    if not value:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    def __init__(self) -> None:
        self.ENV: str = os.getenv("ENV", "development")
        self.DEBUG: bool = _as_bool(os.getenv("DEBUG", "true"), default=True)
        self.PORT: int = int(os.getenv("PORT", "8000"))
        self.DB_PATH: str = os.getenv("DB_PATH", "./study_companion.db")
        self.DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{self.DB_PATH}")
        self.REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

        # LLM Settings
        self.GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
        self.LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
        self.EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-004")


settings = Settings()
