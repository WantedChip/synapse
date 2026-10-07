"""Tests for the Automated Checks-Only CI Pipeline (v1.0.2).

Validates .github/workflows/ci.yml structure, triggers, jobs, steps,
YAML syntax, security permissions, static asset checks, and enforces
the hard boundary of zero deployment steps, zero secrets, and zero
automated releases.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"


@pytest.fixture(scope="module")
def ci_yaml_content() -> str:
    """Reads raw .github/workflows/ci.yml content."""
    assert CI_WORKFLOW_PATH.exists(), f"CI workflow file not found at {CI_WORKFLOW_PATH}"
    return CI_WORKFLOW_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ci_data(ci_yaml_content: str) -> dict[str, Any]:
    """Parses .github/workflows/ci.yml into Python dictionary."""
    data = yaml.safe_load(ci_yaml_content)
    assert isinstance(data, dict), "CI workflow must parse to a top-level mapping"
    return data


class TestCIWorkflowStructure:
    """Validates top-level workflow configuration, triggers, and permissions."""

    def test_ci_workflow_file_exists(self) -> None:
        """ci.yml must exist under .github/workflows/."""
        assert CI_WORKFLOW_PATH.is_file()

    def test_workflow_name(self, ci_data: dict[str, Any]) -> None:
        """Workflow must define a descriptive name."""
        name = ci_data.get("name")
        assert name is not None
        assert "CI" in str(name) or "Check" in str(name)

    def test_workflow_triggers(self, ci_data: dict[str, Any]) -> None:
        """Workflow must trigger on push to main and pull_request targeting main."""
        # In YAML 1.1, 'on' key may parse as boolean True or string 'on'
        triggers = ci_data.get("on") or ci_data.get(True)
        assert triggers is not None, "Workflow must define triggers ('on')"
        assert isinstance(triggers, dict), "Triggers must be a mapping"

        # Validate push trigger
        assert "push" in triggers, "Workflow must trigger on push"
        push_branches = triggers["push"].get("branches", [])
        assert "main" in push_branches, "Push trigger must include 'main' branch"

        # Validate pull_request trigger
        assert "pull_request" in triggers, "Workflow must trigger on pull_request"
        pr_branches = triggers["pull_request"].get("branches", [])
        assert "main" in pr_branches, "Pull request trigger must target 'main' branch"

    def test_least_privilege_permissions(self, ci_data: dict[str, Any]) -> None:
        """Workflow must declare read-only permissions for security hardening."""
        permissions = ci_data.get("permissions")
        assert permissions is not None, "Workflow should declare explicit permissions"
        if isinstance(permissions, dict):
            assert permissions.get("contents") == "read"
        else:
            assert permissions == "read-all"


class TestPythonChecksJob:
    """Validates the python-checks job configuration and steps."""

    @pytest.fixture(autouse=True)
    def setup_job(self, ci_data: dict[str, Any]) -> None:
        jobs = ci_data.get("jobs", {})
        assert "python-checks" in jobs, "Job 'python-checks' must be defined"
        self.job = jobs["python-checks"]
        self.steps = self.job.get("steps", [])

    def test_runs_on_ubuntu_latest(self) -> None:
        """python-checks must run on ubuntu-latest."""
        assert self.job.get("runs-on") == "ubuntu-latest"

    def test_checkout_step(self) -> None:
        """Must include actions/checkout step."""
        checkout_steps = [s for s in self.steps if "actions/checkout" in str(s.get("uses", ""))]
        assert len(checkout_steps) >= 1, "Must checkout code using actions/checkout"

    def test_setup_python_step(self) -> None:
        """Must set up Python 3.11 with pip cache."""
        setup_steps = [s for s in self.steps if "actions/setup-python" in str(s.get("uses", ""))]
        assert len(setup_steps) >= 1, "Must set up Python using actions/setup-python"
        step = setup_steps[0]
        with_cfg = step.get("with", {})
        assert str(with_cfg.get("python-version")) == "3.11"
        assert with_cfg.get("cache") == "pip"

    def test_install_dependencies_step(self) -> None:
        """Must install package in editable mode with dev dependencies."""
        run_commands = " ".join([str(s.get("run", "")) for s in self.steps])
        assert (
            'pip install -e ".[dev]"' in run_commands or "pip install -e '.[dev]'" in run_commands
        )

    def test_ruff_checks_step(self) -> None:
        """Must run ruff check and ruff format --check."""
        run_commands = " ".join([str(s.get("run", "")) for s in self.steps])
        assert "ruff check ." in run_commands
        assert "ruff format --check ." in run_commands

    def test_mypy_typecheck_step(self) -> None:
        """Must run mypy typechecking over synapse/."""
        run_commands = " ".join([str(s.get("run", "")) for s in self.steps])
        assert "mypy synapse/" in run_commands

    def test_pytest_suite_step(self) -> None:
        """Must run pytest test suite."""
        run_commands = " ".join([str(s.get("run", "")) for s in self.steps])
        assert "pytest tests/" in run_commands


class TestStaticAssetChecksJob:
    """Validates the static-asset-checks job configuration and steps."""

    @pytest.fixture(autouse=True)
    def setup_job(self, ci_data: dict[str, Any]) -> None:
        jobs = ci_data.get("jobs", {})
        assert "static-asset-checks" in jobs, "Job 'static-asset-checks' must be defined"
        self.job = jobs["static-asset-checks"]
        self.steps = self.job.get("steps", [])

    def test_runs_on_ubuntu_latest(self) -> None:
        """static-asset-checks must run on ubuntu-latest."""
        assert self.job.get("runs-on") == "ubuntu-latest"

    def test_checkout_step(self) -> None:
        """Must include actions/checkout step."""
        checkout_steps = [s for s in self.steps if "actions/checkout" in str(s.get("uses", ""))]
        assert len(checkout_steps) >= 1, "Must checkout code using actions/checkout"

    def test_setup_node_step(self) -> None:
        """Must set up Node 20."""
        setup_steps = [s for s in self.steps if "actions/setup-node" in str(s.get("uses", ""))]
        assert len(setup_steps) >= 1, "Must set up Node using actions/setup-node"
        step = setup_steps[0]
        with_cfg = step.get("with", {})
        assert str(with_cfg.get("node-version")) in ["20", "20.x"]

    def test_essential_ui_files_check_step(self) -> None:
        """Must validate presence of index.html, _headers, fonts, wrangler, policies, css, js."""
        run_commands = "\n".join([str(s.get("run", "")) for s in self.steps])
        required_paths = [
            "synapse/ui/index.html",
            "synapse/ui/_headers",
            "synapse/ui/fonts",
            "wrangler.jsonc",
            "synapse/ui/privacy.html",
            "synapse/ui/terms.html",
            "synapse/ui/ai-security.html",
            "synapse/ui/css/style.css",
            "synapse/ui/js/app.js",
        ]
        for path_str in required_paths:
            assert path_str in run_commands, f"Missing asset check for: {path_str}"

    def test_wrangler_dry_run_validation_step(self) -> None:
        """Must run wrangler dry-run validation."""
        run_commands = "\n".join([str(s.get("run", "")) for s in self.steps])
        assert "wrangler types --dry-run" in run_commands


class TestCIHardBoundaryEnforcement:
    """Enforces zero-deploy, zero-token, and zero-release hard rules."""

    def test_zero_deploy_commands(self, ci_yaml_content: str) -> None:
        """Workflow must contain zero deployment commands."""
        forbidden_patterns = [
            r"wrangler\s+deploy(?!\s+--dry-run)",
            r"npm\s+publish",
            r"twine\s+upload",
            r"docker\s+push",
            r"cf-pages-action",
            r"cloudflare/wrangler-action",
        ]
        for pattern in forbidden_patterns:
            match = re.search(pattern, ci_yaml_content, flags=re.IGNORECASE)
            assert match is None, f"Forbidden deploy pattern found: {pattern}"

    def test_zero_deployment_secrets_or_tokens(self, ci_yaml_content: str) -> None:
        """Workflow must not reference any deployment secrets or tokens."""
        forbidden_tokens = [
            "CLOUDFLARE_API_TOKEN",
            "TWINE_PASSWORD",
            "PYPI_API_TOKEN",
            "NPM_TOKEN",
            "secrets.DEPLOY",
            "secrets.PROD",
        ]
        for token in forbidden_tokens:
            assert token not in ci_yaml_content, f"Forbidden secret/token referenced: {token}"

    def test_zero_automated_releases(self, ci_yaml_content: str) -> None:
        """Workflow must not contain automated release actions or tagging."""
        forbidden_release_keywords = [
            "action-gh-release",
            "release-drafter",
            "create-release",
            "softprops/action-gh-release",
            "git tag v",
            "git push origin --tags",
        ]
        for kw in forbidden_release_keywords:
            assert kw not in ci_yaml_content, f"Forbidden release mechanism found: {kw}"

    def test_all_checked_assets_exist_locally(self, ci_data: dict[str, Any]) -> None:
        """All static asset files verified in the CI job must genuinely exist in the repository."""
        steps = ci_data["jobs"]["static-asset-checks"].get("steps", [])
        run_commands = "\n".join([str(s.get("run", "")) for s in steps])

        # Extract file paths from 'test -f <path>' or 'test -d <path>'
        tested_files = re.findall(r"test\s+-[fd]\s+([^\s|]+)", run_commands)
        assert len(tested_files) >= 5, "Expected at least 5 files/dirs to be tested"

        for file_rel in tested_files:
            file_path = REPO_ROOT / file_rel
            assert file_path.exists(), f"CI validates path {file_rel} but it does not exist on disk"
