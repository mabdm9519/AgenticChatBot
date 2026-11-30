import hashlib
import json
from pathlib import Path
from langchain_ollama import OllamaEmbeddings

from src.config import settings



def _text_hash(text: str) -> str:
    return hashlib.sha256(f"{settings.embedding_model}::{text}".encode("utf-8")).hexdigest()


class OllamaEmbedder:
    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path or (settings.processed_dir / "embeddings_cache.json")
        self._cache: dict[str, list[float]] = {}

        if self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

        self._client = OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
        )

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")


    def embed_document(self, text: str) -> list[float]:
        return self._embed(f"search_document: {text[:6000]}")

    def embed_query(self, text: str) -> list[float]:
        return self._embed(f"search_query: {text[:6000]}")

    def _embed(self, prefixed_text: str) -> list[float]:
        key = _text_hash(prefixed_text)
        if key in self._cache:
            return self._cache[key]

        vec = self._client.embed_query(prefixed_text)

        self._cache[key] = vec
        return vec

    