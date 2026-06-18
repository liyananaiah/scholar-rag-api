from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

# Resolve the root directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    # OpenAI settings
    openai_api_key: str = ""

    # Vector store settings
    chroma_db_dir: str = str(BASE_DIR / "chroma_db")
    embedding_model: str = "all-MiniLM-L6-v2"

    # Settings config to load from .env file
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
