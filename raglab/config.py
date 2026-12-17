"""Central settings, read from environment / .env."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

    dense_model: str = os.getenv("DENSE_MODEL", "BAAI/bge-small-en-v1.5")
    sparse_model: str = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
    rerank_model: str = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")

    data_dir: str = os.getenv("DATA_DIR", "data")
    qdrant_path: str = os.getenv("QDRANT_PATH", "data/qdrant")
    collection: str = "raglab"

    chunk_size: int = int(os.getenv("CHUNK_SIZE", 500))      # characters
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 80))

    candidate_k: int = 20   # how many hits each retriever returns before fusion / rerank
    rrf_k: int = 60         # RRF constant (Cormack et al., 2009)


settings = Settings()
