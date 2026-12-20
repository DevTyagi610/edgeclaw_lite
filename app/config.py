from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings) :
    model_config = SettingsConfigDict(env_file = ".env", extra="ignore")

    # chunking
    chunking_strategy: Literal["fixed", "recursive"] = "recursive"
    chunk_size: int = 800
    chunk_overlap: int = 100

    # retrieval
    top_k: int = 3

    # models / storage
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_path: str = "data/vector_store"


settings = Settings()

