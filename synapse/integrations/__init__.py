"""External LLM and provider integrations for Synapse."""

from synapse.integrations.ollama import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
    OllamaResponseError,
)

__all__ = [
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_OLLAMA_BASE_URL",
    "OllamaClient",
    "OllamaConnectionError",
    "OllamaError",
    "OllamaResponseError",
]
