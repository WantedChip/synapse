"""Ollama local LLM and embedding integration client for Synapse."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_CONNECT_TIMEOUT = 2.0
DEFAULT_REQUEST_TIMEOUT = 60.0


class OllamaError(Exception):
    """Base exception for all Ollama client errors."""


class OllamaConnectionError(OllamaError):
    """Raised when the Ollama server cannot be reached or a connection times out."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an HTTP error status code or invalid payload."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        response_text: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_text = response_text


class OllamaClient:
    """
    HTTP client for communicating with a locally running Ollama instance.

    Provides health checks, embedding generation via /api/embeddings and /api/embed,
    and structured text completions via /api/generate.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        default_model: str = DEFAULT_EMBED_MODEL,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.default_model = default_model
        self._owns_client = client is None

        if client is not None:
            self._client = client
        else:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout, connect=self.connect_timeout),
            )

    def is_available(self) -> bool:
        """
        Check if the Ollama daemon is reachable and responding.

        Returns:
            True if Ollama is running and responds with HTTP 200, False otherwise.
        """
        try:
            resp = self._client.get("/api/tags", timeout=self.connect_timeout)
            return resp.status_code == 200
        except (httpx.RequestError, Exception):
            try:
                resp = self._client.get("/", timeout=self.connect_timeout)
                return resp.status_code == 200
            except (httpx.RequestError, Exception):
                return False

    def list_models(self) -> list[str]:
        """
        List locally available models installed in Ollama.

        Returns:
            List of model names (e.g. ['nomic-embed-text:latest', 'llama3:latest']).
        """
        try:
            resp = self._client.get("/api/tags", timeout=self.timeout)
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama at {self.base_url}: {e}"
            ) from e
        except httpx.RequestError as e:
            raise OllamaConnectionError(f"HTTP request to Ollama failed: {e}") from e

        if resp.status_code != 200:
            raise OllamaResponseError(
                f"Ollama list_models returned status {resp.status_code}: {resp.text}",
                status_code=resp.status_code,
                response_text=resp.text,
            )

        try:
            data = resp.json()
            models = data.get("models", [])
            return [str(m.get("name", "")) for m in models if m.get("name")]
        except Exception as e:
            raise OllamaResponseError(f"Failed to parse model list from Ollama: {e}") from e

    def embed(
        self,
        text: str,
        model: str | None = None,
    ) -> list[float]:
        """
        Generate vector embedding for a single text string using /api/embeddings.

        Args:
            text: Text to embed.
            model: Optional model override (defaults to self.default_model).

        Returns:
            Vector embedding as list of floats.
        """
        target_model = model or self.default_model
        payload = {
            "model": target_model,
            "prompt": text,
        }

        try:
            resp = self._client.post("/api/embeddings", json=payload, timeout=self.timeout)
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama at {self.base_url}: {e}"
            ) from e
        except httpx.RequestError as e:
            raise OllamaConnectionError(f"HTTP request to Ollama failed: {e}") from e

        if resp.status_code != 200:
            raise OllamaResponseError(
                f"Ollama embedding returned status {resp.status_code}: {resp.text}",
                status_code=resp.status_code,
                response_text=resp.text,
            )

        try:
            data = resp.json()
            embedding = data.get("embedding")
            if not isinstance(embedding, list):
                raise ValueError("Response missing 'embedding' list")
            return [float(x) for x in embedding]
        except Exception as e:
            raise OllamaResponseError(f"Failed to parse embedding response: {e}") from e

    def embed_batch(
        self,
        texts: list[str],
        model: str | None = None,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """
        Generate vector embeddings for a list of text strings.

        Attempts modern /api/embed batch endpoint first. If unsupported (HTTP 404),
        falls back gracefully to sequential /api/embeddings calls.

        Args:
            texts: List of text strings to embed.
            model: Optional model override (defaults to self.default_model).
            batch_size: Maximum texts per sub-batch if splitting.

        Returns:
            List of vector embeddings as lists of floats.
        """
        if not texts:
            return []

        target_model = model or self.default_model

        # Attempt /api/embed batch endpoint first
        try:
            resp = self._client.post(
                "/api/embed",
                json={"model": target_model, "input": texts},
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                embeddings = data.get("embeddings")
                if isinstance(embeddings, list) and len(embeddings) == len(texts):
                    return [[float(x) for x in emb] for emb in embeddings]
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama at {self.base_url}: {e}"
            ) from e
        except httpx.RequestError:
            pass  # Fall through to sequential /api/embeddings

        # Fallback: sequential /api/embeddings for each text
        results: list[list[float]] = []
        for text in texts:
            results.append(self.embed(text, model=target_model))
        return results

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        system: str | None = None,
        format: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> str:
        """
        Generate text completion via Ollama /api/generate endpoint.

        Args:
            prompt: Text prompt for the model.
            model: Optional model override.
            system: Optional system prompt instructions.
            format: Optional format constraint (e.g. 'json').
            options: Optional runtime options (temperature, num_ctx, etc.).

        Returns:
            Generated text string response.
        """
        target_model = model or self.default_model
        payload: dict[str, Any] = {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
        }
        if system is not None:
            payload["system"] = system
        if format is not None:
            payload["format"] = format
        if options is not None:
            payload["options"] = options

        try:
            resp = self._client.post("/api/generate", json=payload, timeout=self.timeout)
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama at {self.base_url}: {e}"
            ) from e
        except httpx.RequestError as e:
            raise OllamaConnectionError(f"HTTP request to Ollama failed: {e}") from e

        if resp.status_code != 200:
            raise OllamaResponseError(
                f"Ollama generate returned status {resp.status_code}: {resp.text}",
                status_code=resp.status_code,
                response_text=resp.text,
            )

        try:
            data = resp.json()
            response_text = data.get("response")
            if response_text is None:
                raise ValueError("Response missing 'response' field")
            return str(response_text)
        except Exception as e:
            raise OllamaResponseError(f"Failed to parse generation response: {e}") from e

    def summarize_note(
        self,
        title: str,
        content: str,
        model: str | None = None,
    ) -> dict[str, Any]:
        """
        Generate automated note summarization and wikilink recommendations via /api/generate.

        Args:
            title: Note title.
            content: Note body content.
            model: Optional model override.

        Returns:
            Structured dictionary with 'summary', 'key_takeaways', and 'recommended_links'.
        """
        system_prompt = (
            "You are an expert personal knowledge assistant for Obsidian. "
            "Your task is to analyze note content and produce a concise synthesis, "
            "key takeaways, and relevant conceptual wikilinks formatted as [[Note Title]]."
        )
        user_prompt = (
            f"Analyze and synthesize the following note:\n\n"
            f"Title: {title}\n"
            f"Content:\n{content}\n\n"
            "Return a valid JSON object with exactly these fields:\n"
            "{\n"
            '  "summary": "A 2-4 sentence high-level synthesis of core ideas",\n'
            '  "key_takeaways": ["Takeaway 1", "Takeaway 2", "Takeaway 3"],\n'
            '  "recommended_links": ["[[Conceptual Link 1]]", "[[Conceptual Link 2]]"]\n'
            "}"
        )

        response_raw = self.generate(
            prompt=user_prompt,
            system=system_prompt,
            model=model,
            format="json",
        )

        # Parse JSON output from model with robustness against code fencing
        clean_text = response_raw.strip()
        if clean_text.startswith("```"):
            clean_text = re.sub(r"^```(?:json)?\s*", "", clean_text, flags=re.MULTILINE)
            clean_text = re.sub(r"\s*```$", "", clean_text, flags=re.MULTILINE).strip()

        try:
            parsed = json.loads(clean_text)
            if not isinstance(parsed, dict):
                raise ValueError("Parsed JSON is not an object")
        except Exception:
            # Fallback if model output was not strictly valid JSON
            logger.warning("Could not parse Ollama summary as JSON, using raw text fallback")
            return {
                "summary": clean_text,
                "key_takeaways": [],
                "recommended_links": [],
            }

        # Normalize fields
        summary = str(parsed.get("summary", "")).strip()
        takeaways_raw = parsed.get("key_takeaways", [])
        takeaways = [str(t).strip() for t in takeaways_raw if str(t).strip()]

        links_raw = parsed.get("recommended_links", [])
        normalized_links: list[str] = []
        for link in links_raw:
            link_str = str(link).strip()
            if not link_str:
                continue
            if not link_str.startswith("[["):
                link_str = f"[[{link_str}]]"
            normalized_links.append(link_str)

        return {
            "summary": summary,
            "key_takeaways": takeaways,
            "recommended_links": normalized_links,
        }

    def close(self) -> None:
        """Close the underlying HTTP client session."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
