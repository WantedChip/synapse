"""Local embedding generator using sentence-transformers with hardware acceleration fallback."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from synapse.models import MarkdownChunk

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384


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
    Sentence-transformers embedding engine with local weight caching and device fallback.

    Supports dependency injection via a custom callable (`embed_fn`) for rapid,
    offline testing without requiring internet access or model weight downloads.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        cache_folder: str | Path | None = None,
        device: str | None = None,
        dimension: int = DEFAULT_EMBEDDING_DIM,
        normalize_embeddings: bool = True,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_folder = resolve_cache_folder(cache_folder)
        self.device = device if device is not None else get_optimal_device()
        self.dimension = dimension
        self.normalize_embeddings = normalize_embeddings
        self._embed_fn = embed_fn
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer | None:
        """Lazily load the SentenceTransformer model on first usage."""
        if self._embed_fn is not None:
            return None
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            cache_dir_str = str(self.cache_folder) if self.cache_folder else None
            logger.info(
                "Loading SentenceTransformer model %s on device %s",
                self.model_name,
                self.device,
            )
            self._model = SentenceTransformer(
                self.model_name,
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

        model = self.model
        if model is None:
            raise RuntimeError("Embedder model is not initialized and no embed_fn was provided.")

        embeddings: Any = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )

        return [list(map(float, vec)) for vec in embeddings]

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


Embedder = LocalEmbedder
