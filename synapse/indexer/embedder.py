"""Embedding generator supporting local sentence-transformers and Ollama with graceful fallback."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from synapse.integrations.ollama import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    OllamaClient,
    OllamaError,
)
from synapse.models import MarkdownChunk

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_OLLAMA_DIM = 768


def get_optimal_device() -> str:
    """
    Detect the most performant available computing device for embedding generation.

    Checks for CUDA (NVIDIA) and MPS (Apple Silicon), falling back safely to CPU.
    """
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except (ImportError, Exception):
        pass
    return "cpu"


def resolve_cache_folder(cache_folder: str | Path | None = None) -> Path | None:
    """
    Resolve and validate local model weights cache directory.

    If not explicitly provided, sentence-transformers will use its default
    (~/.cache/huggingface/hub or HF_HOME).
    """
    if cache_folder is None:
        return None
    resolved = Path(cache_folder).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


class LocalEmbedder:
    """
    Multi-provider embedding engine supporting local sentence-transformers and Ollama.

    Features:
    - Provider selection via `embedding_provider` ("sentence-transformers" vs "ollama").
    - Automatic graceful failover to sentence-transformers if Ollama is unreachable.
    - Custom dependency injection via `embed_fn` for fast unit and integration tests.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        cache_folder: str | Path | None = None,
        device: str | None = None,
        dimension: int | None = None,
        normalize_embeddings: bool = True,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        embedding_provider: str = "sentence-transformers",
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        ollama_client: OllamaClient | None = None,
        fallback_to_local: bool = True,
    ) -> None:
        self.embedding_provider = embedding_provider.lower().strip()
        self.active_provider = self.embedding_provider
        self.ollama_base_url = ollama_base_url
        self.fallback_to_local = fallback_to_local
        self.cache_folder = resolve_cache_folder(cache_folder)
        self.device = device if device is not None else get_optimal_device()
        self.normalize_embeddings = normalize_embeddings
        self._embed_fn = embed_fn
        self._model: SentenceTransformer | None = None

        # Setup Ollama client if provider is ollama
        if self.embedding_provider in ("ollama", "local-ollama"):
            self.ollama_model = (
                model_name if model_name != DEFAULT_MODEL_NAME else DEFAULT_EMBED_MODEL
            )
            self.model_name = self.ollama_model
            self.dimension = dimension or DEFAULT_OLLAMA_DIM
            self.ollama_client: OllamaClient | None = (
                ollama_client
                if ollama_client is not None
                else OllamaClient(
                    base_url=self.ollama_base_url,
                    default_model=self.ollama_model,
                )
            )
        else:
            self.model_name = model_name
            self.dimension = dimension or DEFAULT_EMBEDDING_DIM
            self.ollama_client = ollama_client
            self.ollama_model = DEFAULT_EMBED_MODEL

    @property
    def model(self) -> SentenceTransformer | None:
        """Lazily load the SentenceTransformer model on first usage."""
        if self._embed_fn is not None:
            return None
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            cache_dir_str = str(self.cache_folder) if self.cache_folder else None
            # If falling back from Ollama, use sentence-transformers default model
            st_model_name = (
                self.model_name
                if self.active_provider == "sentence-transformers"
                and self.model_name != DEFAULT_EMBED_MODEL
                else DEFAULT_MODEL_NAME
            )
            logger.info(
                "Loading SentenceTransformer model %s on device %s",
                st_model_name,
                self.device,
            )
            self._model = SentenceTransformer(
                st_model_name,
                device=self.device,
                cache_folder=cache_dir_str,
            )
            try:
                dim = self._model.get_sentence_embedding_dimension()
                if dim is not None:
                    self.dimension = int(dim)
            except Exception:
                pass
        return self._model

    def _ensure_active_provider(self) -> str:
        """Verify Ollama reachability if configured, switching to local if unavailable."""
        if self.active_provider in ("ollama", "local-ollama") and self._embed_fn is None:
            if self.ollama_client is None or not self.ollama_client.is_available():
                if self.fallback_to_local:
                    logger.warning(
                        "Ollama at %s unavailable. Failing over to sentence-transformers.",
                        self.ollama_base_url,
                    )
                    self.active_provider = "sentence-transformers"
                    self.dimension = DEFAULT_EMBEDDING_DIM
                else:
                    raise OllamaError(
                        f"Ollama provider requested but {self.ollama_base_url} is unreachable."
                    )
        return self.active_provider

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        """
        Generate embedding vectors for a batch of text strings.

        Args:
            texts: List of text strings to embed.
            batch_size: Batch size for model inference.

        Returns:
            List of float embedding vectors.
        """
        if not texts:
            return []

        # If custom embed_fn is injected, delegate directly
        if self._embed_fn is not None:
            results = self._embed_fn(texts)
            if results and len(results[0]) != self.dimension:
                self.dimension = len(results[0])
            return results

        provider = self._ensure_active_provider()

        if provider in ("ollama", "local-ollama") and self.ollama_client is not None:
            try:
                embeddings = self.ollama_client.embed_batch(
                    texts=texts,
                    model=self.ollama_model,
                    batch_size=batch_size,
                )
                if embeddings and len(embeddings[0]) != self.dimension:
                    self.dimension = len(embeddings[0])
                return embeddings
            except Exception as e:
                if self.fallback_to_local:
                    logger.warning(
                        "Ollama embedding request failed (%s). Failing over to local model.",
                        e,
                    )
                    self.active_provider = "sentence-transformers"
                    self.dimension = DEFAULT_EMBEDDING_DIM
                else:
                    raise

        # sentence-transformers execution path
        model = self.model
        if model is None:
            raise RuntimeError("Embedder model is not initialized and no embed_fn was provided.")

        embeddings_any: Any = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )

        results = [list(map(float, vec)) for vec in embeddings_any]
        if results and len(results[0]) != self.dimension:
            self.dimension = len(results[0])
        return results

    def embed_query(self, query: str) -> list[float]:
        """
        Generate an embedding vector for a single search query text.

        Args:
            query: Query text string.

        Returns:
            Embedding vector as list of floats.
        """
        results = self.embed_batch([query], batch_size=1)
        if not results:
            return [0.0] * self.dimension
        return results[0]

    def embed_chunks(
        self,
        chunks: list[MarkdownChunk],
        batch_size: int = 32,
    ) -> list[MarkdownChunk]:
        """
        Generate embeddings for a list of MarkdownChunk instances and populate
        their embedding fields in-place.

        Args:
            chunks: List of MarkdownChunk instances.
            batch_size: Batch size for model inference.

        Returns:
            The input chunks list with embedding vectors populated.
        """
        if not chunks:
            return []

        texts = [chunk.content for chunk in chunks]
        embeddings = self.embed_batch(texts, batch_size=batch_size)

        for chunk, emb in zip(chunks, embeddings, strict=True):
            chunk.embedding = emb

        return chunks


class OllamaEmbedder(LocalEmbedder):
    """Convenience embedder subclass defaulting to Ollama provider."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        dimension: int = DEFAULT_OLLAMA_DIM,
        client: OllamaClient | None = None,
        fallback_to_local: bool = True,
    ) -> None:
        super().__init__(
            model_name=model_name,
            dimension=dimension,
            embedding_provider="ollama",
            ollama_base_url=base_url,
            ollama_client=client,
            fallback_to_local=fallback_to_local,
        )


Embedder = LocalEmbedder
