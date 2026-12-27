"""Application settings, read from the environment (or a local .env file)."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = ""
    # Groq retires models regularly, so the name must stay configurable:
    # https://console.groq.com/docs/deprecations
    model: str = "openai/gpt-oss-120b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    documents_dir: Path = ROOT / "documents"
    index_dir: Path = ROOT / ".omnidata" / "index"
    # All visitors share one documents folder, so turn uploads off on a public server.
    allow_uploads: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            model=os.getenv("OMNIDATA_MODEL") or cls.model,
            embedding_model=os.getenv("OMNIDATA_EMBEDDING_MODEL") or cls.embedding_model,
            allow_uploads=os.getenv("OMNIDATA_ALLOW_UPLOADS", "true").lower() != "false",
        )
