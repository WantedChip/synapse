"""Unit tests for Synapse configuration loading, validation, and domain models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import synapse
from synapse.config import (
    SynapseConfig,
    extract_env_config,
    load_config,
    load_yaml_config,
    parse_env_file,
)
from synapse.models import (
    GraphEdge,
    GraphNode,
    IndexState,
    MarkdownChunk,
    NoteMetadata,
)


class TestPackageMetadata:
    """Verify package version and exported symbols."""

    def test_version_string(self) -> None:
        assert synapse.__version__ == "0.1.0"

    def test_package_exports(self) -> None:
        assert hasattr(synapse, "SynapseConfig")
        assert hasattr(synapse, "load_config")
        assert hasattr(synapse, "NoteMetadata")
        assert hasattr(synapse, "MarkdownChunk")
        assert hasattr(synapse, "GraphNode")
        assert hasattr(synapse, "GraphEdge")
        assert hasattr(synapse, "IndexState")


class TestSynapseConfigValidation:
    """Test validation rules for SynapseConfig."""

    def test_valid_minimal_config(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()

        config = SynapseConfig(vault_path=vault)
        assert config.vault_path == vault.resolve()
        assert config.database_dir == (Path.home() / ".synapse").resolve()
        assert config.model_name == "all-MiniLM-L6-v2"
        assert config.ignored_folders == [".git", ".obsidian", "trash", ".trash"]
        assert config.host == "127.0.0.1"
        assert config.port == 8765

    def test_nonexistent_vault_path_raises_error(self, tmp_path: Path) -> None:
        non_existent = tmp_path / "does_not_exist"
        with pytest.raises(ValidationError) as exc_info:
            SynapseConfig(vault_path=non_existent)
        assert "Vault path does not exist" in str(exc_info.value)

    def test_file_as_vault_path_raises_error(self, tmp_path: Path) -> None:
        file_path = tmp_path / "note.md"
        file_path.write_text("Hello world", encoding="utf-8")

        with pytest.raises(ValidationError) as exc_info:
            SynapseConfig(vault_path=file_path)
        assert "Vault path is not a directory" in str(exc_info.value)

    def test_empty_vault_path_raises_error(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            SynapseConfig(vault_path="")  # type: ignore[arg-type]
        assert "Vault path is required and cannot be empty" in str(exc_info.value)

    def test_database_dir_custom_and_expansion(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        custom_db = tmp_path / "custom_db"

        config = SynapseConfig(vault_path=vault, database_dir=custom_db)
        assert config.database_dir == custom_db.resolve()

    def test_ignored_folders_parsing(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()

        # Comma-separated string
        config_csv = SynapseConfig.model_validate(
            {"vault_path": vault, "ignored_folders": ".git, .obsidian, archive, private"}
        )
        assert config_csv.ignored_folders == [".git", ".obsidian", "archive", "private"]

        # JSON array string
        config_json = SynapseConfig.model_validate(
            {"vault_path": vault, "ignored_folders": '[".git", "custom_ignored"]'}
        )
        assert config_json.ignored_folders == [".git", "custom_ignored"]

    def test_port_validation(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()

        # Valid string port converted to int
        config = SynapseConfig.model_validate({"vault_path": vault, "port": "9000"})
        assert config.port == 9000

        # Out-of-bounds port
        with pytest.raises(ValidationError) as exc_info:
            SynapseConfig(vault_path=vault, port=70000)
        assert "Port must be between 1 and 65535" in str(exc_info.value)

        # Invalid port value
        with pytest.raises(ValidationError) as exc_info:
            SynapseConfig.model_validate({"vault_path": vault, "port": "invalid"})
        assert "Port must be an integer" in str(exc_info.value)


class TestConfigPriorityHierarchy:
    """Verify that configuration merges and priorities hold: overrides > env > yaml > defaults."""

    def test_yaml_overrides_defaults(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        yaml_file = tmp_path / "synapse.yaml"
        yaml_file.write_text(
            f"""
vault_path: "{vault.as_posix()}"
model_name: "custom-local-model"
port: 9090
host: "0.0.0.0"
ignored_folders:
  - ".git"
  - "archive"
""",
            encoding="utf-8",
        )

        config = load_config(config_path=yaml_file)
        assert config.vault_path == vault.resolve()
        assert config.model_name == "custom-local-model"
        assert config.port == 9090
        assert config.host == "0.0.0.0"
        assert config.ignored_folders == [".git", "archive"]

    def test_env_file_overrides_yaml(self, tmp_path: Path) -> None:
        vault_yaml = tmp_path / "vault_yaml"
        vault_yaml.mkdir()
        vault_env = tmp_path / "vault_env"
        vault_env.mkdir()

        yaml_file = tmp_path / "synapse.yaml"
        yaml_file.write_text(
            f"""
vault_path: "{vault_yaml.as_posix()}"
port: 8000
model_name: "yaml-model"
""",
            encoding="utf-8",
        )

        env_file = tmp_path / ".env"
        env_file.write_text(
            f"""
SYNAPSE_VAULT_PATH="{vault_env.as_posix()}"
SYNAPSE_PORT=8888
SYNAPSE_MODEL="env-model"
""",
            encoding="utf-8",
        )

        config = load_config(config_path=yaml_file, env_file=env_file)
        assert config.vault_path == vault_env.resolve()
        assert config.port == 8888
        assert config.model_name == "env-model"

    def test_os_environ_overrides_env_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vault_env = tmp_path / "vault_env"
        vault_env.mkdir()
        vault_os = tmp_path / "vault_os"
        vault_os.mkdir()

        env_file = tmp_path / ".env"
        env_file.write_text(
            f"""
SYNAPSE_VAULT_PATH="{vault_env.as_posix()}"
SYNAPSE_PORT=8888
""",
            encoding="utf-8",
        )

        monkeypatch.setenv("SYNAPSE_VAULT_PATH", str(vault_os))
        monkeypatch.setenv("SYNAPSE_PORT", "9999")

        config = load_config(env_file=env_file)
        assert config.vault_path == vault_os.resolve()
        assert config.port == 9999

    def test_explicit_overrides_beat_everything(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vault_env = tmp_path / "vault_env"
        vault_env.mkdir()
        vault_override = tmp_path / "vault_override"
        vault_override.mkdir()

        yaml_file = tmp_path / "synapse.yaml"
        yaml_file.write_text("port: 8000\n", encoding="utf-8")

        monkeypatch.setenv("SYNAPSE_VAULT_PATH", str(vault_env))
        monkeypatch.setenv("SYNAPSE_PORT", "8888")

        config = load_config(
            config_path=yaml_file,
            vault_path=vault_override,
            port=7777,
        )
        assert config.vault_path == vault_override.resolve()
        assert config.port == 7777

    def test_load_default_template_with_env_vault(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify reading the repository's config/synapse.yaml with SYNAPSE_VAULT_PATH provided."""
        vault = tmp_path / "my_vault"
        vault.mkdir()

        template_yaml = Path(__file__).resolve().parent.parent / "config" / "synapse.yaml"
        assert template_yaml.is_file(), "config/synapse.yaml template must exist"

        monkeypatch.setenv("SYNAPSE_VAULT_PATH", str(vault))
        config = load_config(config_path=template_yaml)
        assert config.vault_path == vault.resolve()
        assert config.model_name == "all-MiniLM-L6-v2"
        assert config.port == 8765

    def test_missing_config_file_raises_error(self, tmp_path: Path) -> None:
        nonexistent = tmp_path / "missing.yaml"
        with pytest.raises(FileNotFoundError):
            load_config(config_path=nonexistent)


class TestEnvAndYamlParsers:
    """Direct tests for env and yaml helper parsing logic."""

    def test_parse_env_file_features(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            """
# Comment line
EMPTY=
SINGLE_QUOTED='hello world'
DOUBLE_QUOTED="quoted value"
INLINE_COMMENT=val # comment text
UNQUOTED=some_value
""",
            encoding="utf-8",
        )

        data = parse_env_file(env_file)
        assert data["EMPTY"] == ""
        assert data["SINGLE_QUOTED"] == "hello world"
        assert data["DOUBLE_QUOTED"] == "quoted value"
        assert data["INLINE_COMMENT"] == "val"
        assert data["UNQUOTED"] == "some_value"

    def test_load_yaml_nested_server_and_aliases(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "nested.yaml"
        yaml_file.write_text(
            """
model: "bge-small-en-v1.5"
db_dir: "/data/synapse"
server:
  host: "0.0.0.0"
  port: 8080
""",
            encoding="utf-8",
        )

        data = load_yaml_config(yaml_file)
        assert data["model_name"] == "bge-small-en-v1.5"
        assert data["database_dir"] == "/data/synapse"
        assert data["host"] == "0.0.0.0"
        assert data["port"] == 8080

    def test_extract_env_config(self) -> None:
        env_dict = {
            "SYNAPSE_VAULT_PATH": "/vault",
            "SYNAPSE_DB_DIR": "/custom_db",
            "SYNAPSE_MODEL_NAME": "custom_model",
            "SYNAPSE_IGNORED_FOLDERS": "a,b,c",
            "SYNAPSE_HOST": "127.0.0.1",
            "SYNAPSE_PORT": "9123",
        }
        extracted = extract_env_config(env_dict)
        assert extracted["vault_path"] == "/vault"
        assert extracted["database_dir"] == "/custom_db"
        assert extracted["model_name"] == "custom_model"
        assert extracted["ignored_folders"] == "a,b,c"
        assert extracted["host"] == "127.0.0.1"
        assert extracted["port"] == "9123"


class TestCoreDomainModels:
    """Test serialization, deserialization, and methods of core domain models."""

    def test_note_metadata_roundtrip(self) -> None:
        meta_dict: dict[str, Any] = {
            "id": "2026-06-22-1432-citation-fix",
            "created": "2026-06-22T14:32:00+05:30",
            "source_agent": "claude-code",
            "source_session": "sess_8f3a",
            "status": "draft",
            "supersedes": "prior_note_id",
            "superseded_by": None,
            "confidence": "medium",
            "tags": ["fain", "literature-review"],
            "links": ["[[FAIN Review]]", "[[Attribution]]"],
            "custom_attribute": "arbitrary_frontmatter_value",
        }

        meta = NoteMetadata.model_validate(meta_dict)
        assert meta.id == "2026-06-22-1432-citation-fix"
        assert meta.source_agent == "claude-code"
        assert meta.tags == ["fain", "literature-review"]
        # Extra frontmatter preserved
        assert meta.__pydantic_extra__ is not None
        assert meta.__pydantic_extra__["custom_attribute"] == "arbitrary_frontmatter_value"

        # JSON serialization roundtrip
        json_str = meta.model_dump_json()
        deserialized = NoteMetadata.model_validate_json(json_str)
        assert deserialized.id == meta.id
        assert deserialized.tags == meta.tags

    def test_markdown_chunk_serialization(self) -> None:
        chunk = MarkdownChunk(
            id="notes/review.md#0",
            note_path="notes/review.md",
            chunk_index=0,
            content="## Overview\nThis is the markdown chunk content.",
            header="## Overview",
            token_count=12,
            start_line=1,
            end_line=5,
            metadata={"tag": "concept"},
            embedding=[0.1, 0.2, 0.3],
        )

        chunk_json = chunk.model_dump_json()
        data = json.loads(chunk_json)
        assert data["id"] == "notes/review.md#0"
        assert data["token_count"] == 12
        assert data["embedding"] == [0.1, 0.2, 0.3]

        rebuilt = MarkdownChunk.model_validate_json(chunk_json)
        assert rebuilt.chunk_index == 0
        assert rebuilt.content == chunk.content

    def test_graph_node_path_defaulting(self) -> None:
        node = GraphNode(
            id="concepts/entropy.md",
            title="Entropy in Machine Learning",
            mtime=1700000000.0,
            tags=["ml", "information-theory"],
            frontmatter={"author": "claude"},
        )
        # Default path resolves to id
        assert node.path == "concepts/entropy.md"
        assert node.status == "draft"

        # Explicit path retained
        node_with_path = GraphNode(
            id="node-123",
            title="Custom Title",
            path="notes/custom.md",
        )
        assert node_with_path.path == "notes/custom.md"

        # Roundtrip
        node_json = node.model_dump_json()
        rebuilt = GraphNode.model_validate_json(node_json)
        assert rebuilt.id == node.id
        assert rebuilt.path == node.path

    def test_graph_edge_serialization(self) -> None:
        edge = GraphEdge(
            source_id="notes/a.md",
            target_id="notes/b.md",
            type="wikilink",
            weight=1.5,
            context_snippet="As discussed in [[notes/b.md]] earlier",
        )

        dumped = edge.model_dump()
        assert dumped["source_id"] == "notes/a.md"
        assert dumped["weight"] == 1.5

        rebuilt = GraphEdge.model_validate(dumped)
        assert rebuilt.target_id == "notes/b.md"
        assert rebuilt.context_snippet == edge.context_snippet

    def test_index_state_operations(self) -> None:
        state = IndexState()
        assert state.status == "idle"
        assert state.indexed_notes_count == 0

        # Update note hash
        state.update_note_hash("notes/a.md", "hash123")
        assert state.note_hashes["notes/a.md"] == "hash123"

        # Add tombstone
        state.add_tombstone("notes/a.md")
        assert "notes/a.md" in state.tombstones
        assert "notes/a.md" not in state.note_hashes

        # Remove tombstone
        state.remove_tombstone("notes/a.md")
        assert "notes/a.md" not in state.tombstones

        # Update note hash clears tombstone if re-added
        state.add_tombstone("notes/b.md")
        assert "notes/b.md" in state.tombstones
        state.update_note_hash("notes/b.md", "hash456")
        assert "notes/b.md" not in state.tombstones
        assert state.note_hashes["notes/b.md"] == "hash456"

        # Serialization roundtrip
        state_json = state.model_dump_json()
        rebuilt = IndexState.model_validate_json(state_json)
        assert rebuilt.note_hashes == state.note_hashes


class TestEdgeCasesAndFallbacks:
    """Test edge cases in field normalization, YAML parsing, and env resolution."""

    def test_field_validators_fallbacks(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()

        # None / empty fallbacks for optional fields
        config = SynapseConfig.model_validate(
            {
                "vault_path": vault,
                "database_dir": "",
                "model_name": "",
                "ignored_folders": None,
                "host": "",
            }
        )
        assert config.database_dir == (Path.home() / ".synapse").resolve()
        assert config.model_name == "all-MiniLM-L6-v2"
        assert config.ignored_folders == [".git", ".obsidian", "trash", ".trash"]
        assert config.host == "127.0.0.1"

    def test_ignored_folders_invalid_json_fallback_and_iterable(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()

        # Malformed JSON that starts and ends with brackets
        config = SynapseConfig.model_validate(
            {"vault_path": vault, "ignored_folders": "[not-json, test]"}
        )
        assert config.ignored_folders == ["[not-json", "test]"]

        # Iterable (tuple) input
        config_tuple = SynapseConfig.model_validate(
            {"vault_path": vault, "ignored_folders": (".git", "tmp")}
        )
        assert config_tuple.ignored_folders == [".git", "tmp"]

    def test_parse_env_file_missing_returns_empty(self, tmp_path: Path) -> None:
        missing = tmp_path / "nonexistent.env"
        assert parse_env_file(missing) == {}

    def test_load_config_missing_explicit_env_file_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        missing_env = tmp_path / "missing.env"
        with pytest.raises(FileNotFoundError):
            load_config(env_file=missing_env, vault_path=vault)

    def test_load_config_with_synapse_config_path_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        custom_yaml = tmp_path / "custom.yaml"
        custom_yaml.write_text(f'vault_path: "{vault.as_posix()}"\nport: 7654\n', encoding="utf-8")

        monkeypatch.setenv("SYNAPSE_CONFIG_PATH", str(custom_yaml))
        config = load_config()
        assert config.port == 7654

        # Nonexistent SYNAPSE_CONFIG_PATH raises
        monkeypatch.setenv("SYNAPSE_CONFIG_PATH", str(tmp_path / "nonexistent.yaml"))
        with pytest.raises(FileNotFoundError):
            load_config()

    def test_load_config_with_synapse_env_file_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        custom_env = tmp_path / "custom.env"
        custom_env.write_text(
            f'SYNAPSE_VAULT_PATH="{vault.as_posix()}"\nSYNAPSE_PORT=7788\n', encoding="utf-8"
        )

        monkeypatch.setenv("SYNAPSE_ENV_FILE", str(custom_env))
        config = load_config()
        assert config.port == 7788

    def test_load_yaml_empty_and_invalid(self, tmp_path: Path) -> None:
        empty_yaml = tmp_path / "empty.yaml"
        empty_yaml.write_text("# Just comments\n", encoding="utf-8")
        assert load_yaml_config(empty_yaml) == {}

        invalid_yaml = tmp_path / "invalid.yaml"
        invalid_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ValueError) as exc_info:
            load_yaml_config(invalid_yaml)
        assert "must be a mapping" in str(exc_info.value)
