"""Configuration schemas and multi-source loader for Synapse."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class SynapseConfig(BaseModel):
    """
    Core Synapse configuration schema.

    Validates vault paths, database directory locations, local embedding models,
    indexing exclusion rules, and local HTTP server settings.
    """

    model_config = ConfigDict(extra="ignore")

    vault_path: Path
    database_dir: Path = Field(default_factory=lambda: Path.home() / ".synapse")
    model_name: str = "all-MiniLM-L6-v2"
    ignored_folders: list[str] = Field(
        default_factory=lambda: [".git", ".obsidian", "trash", ".trash"]
    )
    host: str = "127.0.0.1"
    port: int = 8765
    rerank_alpha: float = 0.25
    embedding_provider: str = "sentence-transformers"
    ollama_base_url: str = "http://localhost:11434"

    @field_validator("vault_path", mode="before")
    @classmethod
    def validate_vault_path(cls, v: Any) -> Path:
        """Validate that vault_path is provided, exists, and is a directory."""
        if v is None or (isinstance(v, str) and not v.strip()):
            raise ValueError(
                "Vault path is required and cannot be empty. Please provide a valid directory path."
            )
        path = Path(v).expanduser().resolve()
        if not path.exists():
            raise ValueError(f"Vault path does not exist: {path}")
        if not path.is_dir():
            raise ValueError(f"Vault path is not a directory: {path}")
        return path

    @field_validator("database_dir", mode="before")
    @classmethod
    def validate_database_dir(cls, v: Any) -> Path:
        """Expand and resolve database directory path."""
        if v is None or (isinstance(v, str) and not v.strip()):
            return (Path.home() / ".synapse").resolve()
        return Path(v).expanduser().resolve()

    @field_validator("model_name", mode="before")
    @classmethod
    def validate_model_name(cls, v: Any) -> str:
        """Ensure model name is non-empty string."""
        if not v or not str(v).strip():
            return "all-MiniLM-L6-v2"
        return str(v).strip()

    @field_validator("ignored_folders", mode="before")
    @classmethod
    def validate_ignored_folders(cls, v: Any) -> list[str]:
        """Normalize ignored folders list, supporting comma-separated strings or JSON arrays."""
        if v is None:
            return [".git", ".obsidian", "trash", ".trash"]
        if isinstance(v, str):
            v_str = v.strip()
            if v_str.startswith("[") and v_str.endswith("]"):
                try:
                    parsed = json.loads(v_str)
                    if isinstance(parsed, list):
                        return [str(item).strip() for item in parsed if str(item).strip()]
                except Exception:
                    pass
            return [item.strip() for item in v_str.split(",") if item.strip()]
        if isinstance(v, list):
            return [str(item).strip() for item in v if str(item).strip()]
        return list(v)

    @field_validator("host", mode="before")
    @classmethod
    def validate_host(cls, v: Any) -> str:
        """Normalize server host string."""
        if not v or not str(v).strip():
            return "127.0.0.1"
        return str(v).strip()

    @field_validator("port", mode="before")
    @classmethod
    def validate_port(cls, v: Any) -> int:
        """Validate port is a valid TCP port number."""
        try:
            port_num = int(v)
        except (ValueError, TypeError) as e:
            raise ValueError(f"Port must be an integer between 1 and 65535, got {v!r}") from e
        if not (1 <= port_num <= 65535):
            raise ValueError(f"Port must be between 1 and 65535, got {port_num}")
        return port_num


def parse_env_file(env_file_path: Path) -> dict[str, str]:
    """Parse a .env file into a dictionary of key-value pairs."""
    env_vars: dict[str, str] = {}
    if not env_file_path.is_file():
        return env_vars

    with open(env_file_path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            key = key.strip()
            val = val.strip()

            if (val.startswith('"') and val.endswith('"')) or (
                val.startswith("'") and val.endswith("'")
            ):
                val = val[1:-1]
            elif " #" in val:
                val = val.split(" #", 1)[0].strip()

            env_vars[key] = val
    return env_vars


def extract_env_config(env_dict: dict[str, str]) -> dict[str, Any]:
    """Extract Synapse configuration options from an environment dictionary."""
    config: dict[str, Any] = {}

    if "SYNAPSE_VAULT_PATH" in env_dict and env_dict["SYNAPSE_VAULT_PATH"]:
        config["vault_path"] = env_dict["SYNAPSE_VAULT_PATH"]

    if "SYNAPSE_DATABASE_DIR" in env_dict and env_dict["SYNAPSE_DATABASE_DIR"]:
        config["database_dir"] = env_dict["SYNAPSE_DATABASE_DIR"]
    elif "SYNAPSE_DB_DIR" in env_dict and env_dict["SYNAPSE_DB_DIR"]:
        config["database_dir"] = env_dict["SYNAPSE_DB_DIR"]

    if "SYNAPSE_MODEL" in env_dict and env_dict["SYNAPSE_MODEL"]:
        config["model_name"] = env_dict["SYNAPSE_MODEL"]
    elif "SYNAPSE_MODEL_NAME" in env_dict and env_dict["SYNAPSE_MODEL_NAME"]:
        config["model_name"] = env_dict["SYNAPSE_MODEL_NAME"]

    if "SYNAPSE_IGNORED_FOLDERS" in env_dict and env_dict["SYNAPSE_IGNORED_FOLDERS"]:
        config["ignored_folders"] = env_dict["SYNAPSE_IGNORED_FOLDERS"]

    if "SYNAPSE_HOST" in env_dict and env_dict["SYNAPSE_HOST"]:
        config["host"] = env_dict["SYNAPSE_HOST"]

    if "SYNAPSE_PORT" in env_dict and env_dict["SYNAPSE_PORT"]:
        config["port"] = env_dict["SYNAPSE_PORT"]

    if "SYNAPSE_RERANK_ALPHA" in env_dict and env_dict["SYNAPSE_RERANK_ALPHA"]:
        try:
            config["rerank_alpha"] = float(env_dict["SYNAPSE_RERANK_ALPHA"])
        except (ValueError, TypeError):
            pass
    elif "SYNAPSE_GRAPH_ALPHA" in env_dict and env_dict["SYNAPSE_GRAPH_ALPHA"]:
        try:
            config["rerank_alpha"] = float(env_dict["SYNAPSE_GRAPH_ALPHA"])
        except (ValueError, TypeError):
            pass

    if "SYNAPSE_EMBEDDING_PROVIDER" in env_dict and env_dict["SYNAPSE_EMBEDDING_PROVIDER"]:
        config["embedding_provider"] = env_dict["SYNAPSE_EMBEDDING_PROVIDER"]

    if "SYNAPSE_OLLAMA_BASE_URL" in env_dict and env_dict["SYNAPSE_OLLAMA_BASE_URL"]:
        config["ollama_base_url"] = env_dict["SYNAPSE_OLLAMA_BASE_URL"]
    elif "SYNAPSE_OLLAMA_URL" in env_dict and env_dict["SYNAPSE_OLLAMA_URL"]:
        config["ollama_base_url"] = env_dict["SYNAPSE_OLLAMA_URL"]

    return config


def load_yaml_config(yaml_path: Path) -> dict[str, Any]:
    """Load configuration dictionary from a YAML file."""
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")

    with open(yaml_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data:
        return {}

    if not isinstance(data, dict):
        raise ValueError(f"YAML configuration must be a mapping, got {type(data).__name__}")

    config: dict[str, Any] = {}
    for key, val in data.items():
        if key == "server" and isinstance(val, dict):
            if "host" in val:
                config["host"] = val["host"]
            if "port" in val:
                config["port"] = val["port"]
        elif key in ("model", "model_name"):
            config["model_name"] = val
        elif key in ("db_dir", "database_dir"):
            config["database_dir"] = val
        elif key in ("rerank_alpha", "graph_alpha", "alpha"):
            try:
                config["rerank_alpha"] = float(val)
            except (ValueError, TypeError):
                pass
        elif key in ("embedding_provider", "provider"):
            config["embedding_provider"] = val
        elif key in ("ollama_base_url", "ollama_url"):
            config["ollama_base_url"] = val
        elif key == "ollama" and isinstance(val, dict):
            if "base_url" in val:
                config["ollama_base_url"] = val["base_url"]
            if "model" in val:
                config["model_name"] = val["model"]
        else:
            config[key] = val

    return config


def load_config(
    config_path: str | Path | None = None,
    env_file: str | Path | None = None,
    **overrides: Any,
) -> SynapseConfig:
    """
    Load Synapse configuration with priority:
    explicit overrides > environment variables > .env file > YAML file > default values.
    """
    merged: dict[str, Any] = {}

    # 1. YAML file
    resolved_config_path: Path | None = None
    if config_path is not None:
        resolved_config_path = Path(config_path).expanduser().resolve()
        if not resolved_config_path.exists():
            raise FileNotFoundError(
                f"Specified configuration file does not exist: {resolved_config_path}"
            )
    elif "SYNAPSE_CONFIG_PATH" in os.environ:
        resolved_config_path = Path(os.environ["SYNAPSE_CONFIG_PATH"]).expanduser().resolve()
        if not resolved_config_path.exists():
            raise FileNotFoundError(f"SYNAPSE_CONFIG_PATH does not exist: {resolved_config_path}")
    else:
        # Check standard default locations
        candidate_paths = [
            Path.cwd() / "config" / "synapse.yaml",
            Path(__file__).resolve().parent.parent / "config" / "synapse.yaml",
            Path.cwd() / "synapse.yaml",
        ]
        for candidate in candidate_paths:
            if candidate.is_file():
                resolved_config_path = candidate
                break

    if resolved_config_path is not None and resolved_config_path.is_file():
        yaml_config = load_yaml_config(resolved_config_path)
        merged.update(yaml_config)

    # 2. .env file
    env_data: dict[str, str] = {}
    if env_file is not None:
        resolved_env_path = Path(env_file).expanduser().resolve()
        if resolved_env_path.is_file():
            env_data.update(parse_env_file(resolved_env_path))
        else:
            raise FileNotFoundError(f"Specified .env file does not exist: {resolved_env_path}")
    elif "SYNAPSE_ENV_FILE" in os.environ:
        resolved_env_path = Path(os.environ["SYNAPSE_ENV_FILE"]).expanduser().resolve()
        if resolved_env_path.is_file():
            env_data.update(parse_env_file(resolved_env_path))
    else:
        for candidate_env in [
            Path.cwd() / ".env",
            Path(__file__).resolve().parent.parent / ".env",
        ]:
            if candidate_env.is_file():
                env_data.update(parse_env_file(candidate_env))
                break

    # 3. Environment variables in os.environ take precedence over .env file
    env_data.update(dict(os.environ))

    # Extract recognized env config
    env_config = extract_env_config(env_data)
    merged.update(env_config)

    # 4. Explicit keyword argument overrides take highest precedence
    for key, val in overrides.items():
        if val is not None:
            merged[key] = val

    return SynapseConfig(**merged)
