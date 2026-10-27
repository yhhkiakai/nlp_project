"""Local BGE embeddings and cosine-similarity retrieval."""
import hashlib
import json
import os
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
RETRIEVER_NAME = "bge-small-zh"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...


class BGEEncoder:
    """Lazy-load the pretrained model so indexing utilities can be tested offline."""

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None,
                 revision: str | None = None, cache_folder: Path | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "BGE dependencies are missing; install requirements.txt before running retrieval"
            ) from exc

        self.model_name = model_name
        self.revision = revision or os.environ.get("RAG_EMBEDDING_REVISION")
        self.device = device or os.environ.get("RAG_EMBEDDING_DEVICE")
        local_snapshot = self._local_snapshot(cache_folder, model_name)
        load_from = str(local_snapshot) if local_snapshot else model_name
        kwargs = {"device": self.device, "cache_folder": str(cache_folder) if cache_folder else None,
                  "local_files_only": bool(local_snapshot)}
        if self.revision:
            kwargs["revision"] = self.revision
        self.model = SentenceTransformer(load_from, **kwargs)

    @staticmethod
    def _local_snapshot(cache_folder: Path | None, model_name: str) -> Path | None:
        if not cache_folder:
            return None
        model_dir = cache_folder / ("models--" + model_name.replace("/", "--"))
        ref = model_dir / "refs/main"
        if not ref.is_file():
            return None
        snapshot = model_dir / "snapshots" / ref.read_text(encoding="utf-8").strip()
        required = ("modules.json", "config_sentence_transformers.json", "config.json")
        return snapshot if all((snapshot / name).is_file() for name in required) else None

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = self.model.encode(texts, batch_size=32, convert_to_numpy=True,
                                    normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        prompted = [QUERY_INSTRUCTION + text for text in texts]
        return self._encode(prompted)


class VectorRetriever:
    """Rank chunks by normalized cosine similarity, with a validated local index cache."""

    def __init__(self, chunks: list[dict], embedder: Embedder, cache_path: Path | None = None):
        if not chunks:
            raise ValueError("corpus contains no chunks")
        self.chunks = chunks
        self.embedder = embedder
        self.ids = [chunk.get("chunk_id") for chunk in chunks]
        if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in self.ids):
            raise ValueError("every corpus chunk must have a non-empty chunk_id")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("corpus contains duplicate chunk_id values")
        if any(not isinstance(chunk.get("text"), str) or not chunk["text"] for chunk in chunks):
            raise ValueError("every corpus chunk must have non-empty text")

        self.signature = self._signature()
        self.embeddings = self._load_or_build(cache_path)

    def _signature(self) -> str:
        identity = {
            "model": getattr(self.embedder, "model_name", type(self.embedder).__name__),
            "revision": getattr(self.embedder, "revision", None),
            "chunks": [[chunk["chunk_id"], chunk["text"]] for chunk in self.chunks],
        }
        raw = json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _normalize(vectors: np.ndarray, expected_rows: int, label: str) -> np.ndarray:
        values = np.asarray(vectors, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != expected_rows or values.shape[1] == 0:
            raise ValueError(f"{label} embeddings have an invalid shape: {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"{label} embeddings contain non-finite values")
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)

    def _load_or_build(self, cache_path: Path | None) -> np.ndarray:
        if cache_path and cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as cached:
                    signature = str(cached["signature"].item())
                    if signature == self.signature:
                        vectors = self._normalize(cached["embeddings"], len(self.chunks), "cached")
                        return vectors
            except (OSError, KeyError, ValueError):
                pass

        vectors = self._normalize(
            self.embedder.embed_documents([chunk["text"] for chunk in self.chunks]),
            len(self.chunks), "document",
        )
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, embeddings=vectors, signature=self.signature)
        return vectors

    def search_many(self, questions: list[str], k: int) -> list[list[tuple[dict, float]]]:
        if k < 1:
            raise ValueError("k must be at least 1")
        if not questions:
            return []
        query_vectors = self._normalize(self.embedder.embed_queries(questions), len(questions), "query")
        if query_vectors.shape[1] != self.embeddings.shape[1]:
            raise ValueError("query and document embedding dimensions do not match")
        scores = query_vectors @ self.embeddings.T
        limit = min(k, len(self.chunks))
        ranked = np.argsort(-scores, axis=1, kind="stable")[:, :limit]
        return [[(self.chunks[int(idx)], float(scores[row, idx])) for idx in indices]
                for row, indices in enumerate(ranked)]
