"""Tests for distribution packaging and platform configurations (v1.0.1).

Validates pyproject.toml, wrangler.jsonc, hatchling build targets,
wheel/sdist bundle contents (including static UI assets and fonts),
and CLI entrypoints.
"""

from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest
from hatchling.build import build_sdist, build_wheel

REPO_ROOT = Path(__file__).resolve().parent.parent


def strip_jsonc_comments(jsonc_content: str) -> str:
    """Strips single-line (//) and multi-line (/* ... */) comments from JSONC content."""
    # Remove block comments
    no_block = re.sub(r"/\*.*?\*/", "", jsonc_content, flags=re.DOTALL)
    # Remove line comments
    no_line = re.sub(r"//.*$", "", no_block, flags=re.MULTILINE)
    return no_line


class TestPyprojectTomlPackaging:
    """Validates pyproject.toml metadata and build configuration."""

    @pytest.fixture(autouse=True)
    def setup_toml(self) -> None:
        self.toml_path = REPO_ROOT / "pyproject.toml"
        assert self.toml_path.exists(), "pyproject.toml must exist at repository root"
        with open(self.toml_path, "rb") as f:
            self.data = tomllib.load(f)

    def test_build_system_configuration(self) -> None:
        """Build system must specify hatchling.build."""
        build_sys = self.data.get("build-system", {})
        assert "hatchling" in build_sys.get("requires", [])
        assert build_sys.get("build-backend") == "hatchling.build"

    def test_project_core_metadata(self) -> None:
        """Project table must contain valid core metadata."""
        project = self.data.get("project", {})
        assert project.get("name") == "synapse-mcp"
        assert project.get("version") == "0.1.0"
        assert bool(project.get("description"))
        assert project.get("license") == {"text": "Apache-2.0"}
        assert project.get("requires-python") == ">=3.11"
        assert "README.md" in project.get("readme", "")

    def test_required_dependencies(self) -> None:
        """Dependencies must specify all mandatory runtime dependencies."""
        project = self.data.get("project", {})
        deps = project.get("dependencies", [])
        dep_str = " ".join(deps)

        expected_pkgs = [
            "mcp>=1.0.0",
            "lancedb>=0.6.0",
            "sentence-transformers>=2.7.0",
            "GitPython>=3.1.40",
            "python-frontmatter>=1.1.0",
            "starlette>=0.37.0",
            "uvicorn>=0.29.0",
            "pydantic>=2.7.0",
            "pyyaml>=6.0.1",
        ]
        for pkg in expected_pkgs:
            pkg_name = pkg.split(">=")[0]
            assert pkg_name in dep_str, f"Missing required dependency: {pkg_name}"

    def test_dev_optional_dependencies(self) -> None:
        """Optional dev dependencies must include test, lint, and packaging tools."""
        project = self.data.get("project", {})
        dev_deps = project.get("optional-dependencies", {}).get("dev", [])
        dev_str = " ".join(dev_deps)

        for pkg in ["pytest", "pytest-asyncio", "ruff", "mypy", "build", "twine"]:
            assert pkg in dev_str, f"Missing dev dependency: {pkg}"

    def test_script_entrypoint(self) -> None:
        """Script entrypoint must map 'synapse' to 'synapse.server:main'."""
        scripts = self.data.get("project", {}).get("scripts", {})
        assert scripts.get("synapse") == "synapse.server:main"

    def test_hatch_build_wheel_targets(self) -> None:
        """Hatch wheel build targets must configure package and UI sources."""
        wheel_target = (
            self.data.get("tool", {})
            .get("hatch", {})
            .get("build", {})
            .get("targets", {})
            .get("wheel", {})
        )
        assert "synapse" in wheel_target.get("packages", [])
        sources = wheel_target.get("sources", {})
        assert sources.get("synapse/ui") == "synapse/ui"


class TestWranglerConfig:
    """Validates Cloudflare Workers Static Assets configuration (wrangler.jsonc)."""

    @pytest.fixture(autouse=True)
    def setup_wrangler(self) -> None:
        self.wrangler_path = REPO_ROOT / "wrangler.jsonc"
        assert self.wrangler_path.exists(), "wrangler.jsonc must exist at repository root"
        raw_text = self.wrangler_path.read_text(encoding="utf-8")
        clean_json = strip_jsonc_comments(raw_text)
        self.config = json.loads(clean_json)

    def test_wrangler_service_name_and_compatibility(self) -> None:
        """Service name and compatibility date must match technical specification."""
        assert self.config.get("name") == "synapse-ui"
        assert self.config.get("compatibility_date") == "2026-09-30"

    def test_wrangler_assets_binding(self) -> None:
        """Assets binding must target ./synapse/ui with SPA fallback and worker priority false."""
        assets = self.config.get("assets", {})
        assert assets.get("directory") == "./synapse/ui"
        assert assets.get("not_found_handling") == "single-page-application"
        assert assets.get("run_worker_first") is False

    def test_wrangler_preview_environment(self) -> None:
        """Preview environment must target synapse-ui-preview."""
        env = self.config.get("env", {})
        assert "preview" in env
        assert env["preview"].get("name") == "synapse-ui-preview"

    def test_asset_directory_contents_exist(self) -> None:
        """Asset directory configured in wrangler.jsonc must exist and contain vital assets."""
        asset_dir = REPO_ROOT / self.config["assets"]["directory"]
        assert asset_dir.is_dir()
        assert (asset_dir / "index.html").is_file()
        assert (asset_dir / "_headers").is_file()
        assert (asset_dir / "fonts").is_dir()
        assert (asset_dir / "css" / "style.css").is_file()
        assert (asset_dir / "js" / "app.js").is_file()


class TestWheelAndSdistBundling:
    """Validates that hatchling builds wheels and sdists containing code and static UI assets."""

    def test_entrypoint_is_importable_and_callable(self) -> None:
        """The entrypoint function 'synapse.server:main' must be importable and callable."""
        module = importlib.import_module("synapse.server")
        main_fn = getattr(module, "main", None)
        assert callable(main_fn), "synapse.server:main must be a callable function"

    def test_build_wheel_contains_python_and_ui_assets(self, tmp_path: Path) -> None:
        """Building wheel must bundle python source code and all static UI assets."""
        wheel_filename = build_wheel(str(tmp_path))
        wheel_file = tmp_path / wheel_filename
        assert wheel_file.is_file()

        with zipfile.ZipFile(wheel_file, "r") as zf:
            namelist = zf.namelist()

            # Verify core Python files
            assert "synapse/__init__.py" in namelist
            assert "synapse/server.py" in namelist
            assert "synapse/ui_server.py" in namelist

            # Verify static UI files
            assert "synapse/ui/index.html" in namelist
            assert "synapse/ui/_headers" in namelist
            assert "synapse/ui/css/style.css" in namelist
            assert "synapse/ui/js/app.js" in namelist
            assert "synapse/ui/privacy.html" in namelist
            assert "synapse/ui/terms.html" in namelist
            assert "synapse/ui/ai-security.html" in namelist

            # Verify all font assets are included
            font_files = list((REPO_ROOT / "synapse" / "ui" / "fonts").glob("*.woff2"))
            assert len(font_files) > 0, "Font directory should contain woff2 fonts"
            for font in font_files:
                expected_archive_path = f"synapse/ui/fonts/{font.name}"
                assert expected_archive_path in namelist, f"Missing font in wheel: {font.name}"

            # Verify entry_points.txt in dist-info
            dist_info_entries = [n for n in namelist if n.endswith("entry_points.txt")]
            assert len(dist_info_entries) == 1
            entry_points_content = zf.read(dist_info_entries[0]).decode("utf-8")
            assert "synapse = synapse.server:main" in entry_points_content

            # Verify METADATA
            dist_info_meta = [n for n in namelist if n.endswith("METADATA")]
            assert len(dist_info_meta) == 1
            meta_content = zf.read(dist_info_meta[0]).decode("utf-8")
            assert "Name: synapse-mcp" in meta_content
            assert "Version: 0.1.0" in meta_content

    def test_build_sdist_contains_source_and_static_assets(self, tmp_path: Path) -> None:
        """Building sdist must bundle source code, manifests, and static assets."""
        sdist_filename = build_sdist(str(tmp_path))
        sdist_file = tmp_path / sdist_filename
        assert sdist_file.is_file()

        with tarfile.open(sdist_file, "r:gz") as tf:
            names = tf.getnames()

            # Must contain root package manifests
            assert any(n.endswith("pyproject.toml") for n in names)
            assert any(n.endswith("README.md") for n in names)
            assert any(n.endswith("LICENSE") for n in names)

            # Must contain python code
            assert any(n.endswith("synapse/server.py") for n in names)

            # Must contain static UI assets
            assert any(n.endswith("synapse/ui/index.html") for n in names)
            assert any(n.endswith("synapse/ui/_headers") for n in names)
            assert any(n.endswith("synapse/ui/css/style.css") for n in names)
            assert any(n.endswith("synapse/ui/js/app.js") for n in names)

    def test_python_m_build_command(self, tmp_path: Path) -> None:
        """Executing 'python -m build --no-isolation' generates both valid sdist and wheel."""
        result = subprocess.run(
            [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(tmp_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"python -m build failed:\n{result.stderr}\n{result.stdout}"

        built_files = list(tmp_path.iterdir())
        whl_files = [f for f in built_files if f.name.endswith(".whl")]
        sdist_files = [f for f in built_files if f.name.endswith(".tar.gz")]

        assert len(whl_files) == 1, f"Expected 1 wheel file, found: {whl_files}"
        assert len(sdist_files) == 1, f"Expected 1 sdist file, found: {sdist_files}"
        assert "synapse_mcp-0.1.0" in whl_files[0].name
        assert "synapse_mcp-0.1.0" in sdist_files[0].name
