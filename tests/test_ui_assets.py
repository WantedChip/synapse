"""
Tests for Synapse High-Contrast Swiss static UI assets, bundled fonts,
design tokens, layout elements, and strict CSP headers (v0.5.1).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from synapse.server import ServerContext
from synapse.ui_server import create_ui_app


def calculate_relative_luminance(hex_color: str) -> float:
    """Calculate WCAG 2.2 relative luminance for a given 6-digit hex color."""
    clean_hex = hex_color.lstrip("#")
    r, g, b = (int(clean_hex[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _channel_lum(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _channel_lum(r) + 0.7152 * _channel_lum(g) + 0.0722 * _channel_lum(b)


def calculate_contrast_ratio(hex1: str, hex2: str) -> float:
    """Calculate WCAG 2.2 contrast ratio between two hex colors."""
    lum1 = calculate_relative_luminance(hex1)
    lum2 = calculate_relative_luminance(hex2)
    lighter = max(lum1, lum2)
    darker = min(lum1, lum2)
    return (lighter + 0.05) / (darker + 0.05)


@pytest.fixture
def ui_dir() -> Path:
    """Path to synapse/ui static asset root directory."""
    path = Path(__file__).resolve().parent.parent / "synapse" / "ui"
    assert path.is_dir(), f"Static asset directory does not exist at {path}"
    return path


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """Starlette test client initialized with clean temporary context."""
    vault = tmp_path / "vault"
    vault.mkdir()
    context = ServerContext(vault_path=vault)
    app = create_ui_app(context=context)
    return TestClient(app)


class TestHtmlShellStructure:
    """Tests verifying 3-column layout, command palette, and zero CDN dependencies."""

    def test_index_html_exists(self, ui_dir: Path) -> None:
        """index.html must exist and contain valid HTML5 markup."""
        index_file = ui_dir / "index.html"
        assert index_file.is_file(), "synapse/ui/index.html is missing"
        content = index_file.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content
        assert '<html lang="en">' in content
        assert "Synapse Cockpit" in content

    def test_zero_external_dependencies(self, ui_dir: Path) -> None:
        """UI must have 0 external CDN script tags, external fonts, or analytics."""
        content = (ui_dir / "index.html").read_text(encoding="utf-8")

        # Prohibit external scripts (http://, https://, or //)
        script_srcs = re.findall(r'<script[^>]+src=["\']([^"\']+)["\']', content)
        for src in script_srcs:
            assert not src.startswith(("http://", "https://", "//")), (
                f"External script detected: {src}"
            )
            assert src.startswith(("/", "./")), f"Script should be local relative/absolute: {src}"

        # Prohibit external stylesheet links (e.g. Google Fonts or external CDNs)
        css_hrefs = re.findall(
            r'<link[^>]+rel=["\']stylesheet["\'][^>]+href=["\']([^"\']+)["\']', content
        )
        for href in css_hrefs:
            assert not href.startswith(("http://", "https://", "//")), (
                f"External stylesheet detected: {href}"
            )
            assert href.startswith(("/", "./")), f"Stylesheet should be local: {href}"

        # Prohibit third-party analytics and tracking domains
        prohibited_domains = [
            "google-analytics",
            "googletagmanager",
            "plausible.io",
            "mixpanel",
            "segment",
            "sentry",
            "fonts.googleapis.com",
            "fonts.gstatic.com",
            "cdnjs.cloudflare.com",
            "cdn.jsdelivr.net",
            "unpkg.com",
        ]
        for domain in prohibited_domains:
            assert domain not in content, f"Prohibited external domain {domain} found in index.html"

    def test_3_column_workbench_grid_structure(self, ui_dir: Path) -> None:
        """Assert presence of the 3-column architectural layout and bottom tray."""
        content = (ui_dir / "index.html").read_text(encoding="utf-8")

        # Top Bar
        assert 'class="synapse-topbar"' in content or 'id="topbar"' in content
        assert "vault-badge" in content or "vault-path" in content

        # Workbench Grid Container
        assert 'class="workbench"' in content or 'id="main-content"' in content

        # Left Rail (280px): Pending branch queue, session ledger tab, status indicators
        assert 'id="rail-left"' in content or 'class="rail rail-left"' in content
        assert 'id="pending-queue"' in content
        assert "tab-pending" in content
        assert "tab-ledger" in content or "panel-ledger" in content

        # Center Stage (flex-1): Diff viewport, conflict resolver, note editor, review controls
        assert 'id="center-stage"' in content or 'class="stage center-stage"' in content
        assert 'id="diff-stage"' in content
        assert 'id="conflict-stage"' in content
        assert 'id="editor-stage"' in content
        assert 'id="btn-merge"' in content
        assert 'id="btn-reject"' in content
        assert 'id="provenance-card"' in content

        # Right Rail (320px): Note metadata inspector, backlinks tray, graph canvas
        assert 'id="rail-right"' in content or 'class="rail rail-right"' in content
        assert 'id="note-inspector"' in content or "metadata-fields" in content
        assert 'id="backlinks-tray"' in content or "backlinks-list" in content
        assert 'id="graph-canvas"' in content
        assert 'id="retrieval-playground"' in content

        # Bottom Status Tray (28px): Localhost port badge, HEAD branch status, policy links
        assert 'id="status-tray"' in content or 'class="status-tray"' in content
        assert "localhost:8765" in content
        assert 'id="tray-head"' in content or "HEAD:" in content

        # Required Policy Links
        assert 'id="link-privacy"' in content
        assert 'id="link-terms"' in content
        assert 'id="link-ai-advisory"' in content
        assert 'id="link-license"' in content
        assert "Privacy" in content
        assert "Terms" in content
        assert "AI Advisory" in content
        assert "Apache 2.0" in content

    def test_command_palette_modal_structure(self, ui_dir: Path) -> None:
        """Assert command palette modal (Cmd+K) markup exists."""
        content = (ui_dir / "index.html").read_text(encoding="utf-8")
        assert 'id="command-palette"' in content or 'id="command-palette-overlay"' in content
        assert 'id="palette-search-input"' in content
        assert "Cmd+K" in content

    def test_accessibility_and_announcers(self, ui_dir: Path) -> None:
        """Assert presence of ARIA live regions for screen readers."""
        content = (ui_dir / "index.html").read_text(encoding="utf-8")
        assert 'aria-live="polite"' in content
        assert 'aria-live="assertive"' in content


class TestCssDesignTokens:
    """Tests verifying Swiss design tokens, color palette, and micro-radii."""

    @pytest.fixture
    def css_content(self, ui_dir: Path) -> str:
        css_file = ui_dir / "css" / "style.css"
        assert css_file.is_file(), "synapse/ui/css/style.css is missing"
        return css_file.read_text(encoding="utf-8")

    def test_canvas_and_surface_tokens(self, css_content: str) -> None:
        """Validate background canvas (#090A0C) and monochromatic surfaces."""
        assert "--bg-canvas: #090a0c" in css_content.lower()
        assert "--bg-surface-subtle: #0d0e12" in css_content.lower()
        assert "--bg-surface-card: #111318" in css_content.lower()
        assert "--bg-surface-elevated: #181b22" in css_content.lower()
        assert "--bg-surface-hover: #202530" in css_content.lower()
        assert "--border-hairline: #222630" in css_content.lower()
        assert "--border-strong: #2e3442" in css_content.lower()

    def test_git_state_tokens(self, css_content: str) -> None:
        """Validate git addition, removal, and staged state color tokens."""
        assert "--git-added-text: #22c55e" in css_content.lower()
        assert "--git-added-bg: #0d2818" in css_content.lower()
        assert "--git-removed-text: #f43f5e" in css_content.lower()
        assert "--git-removed-bg: #2b0e16" in css_content.lower()
        assert "--git-staged-text: #f59e0b" in css_content.lower()
        assert "--git-staged-bg: #291804" in css_content.lower()

    def test_text_hierarchy_tokens(self, css_content: str) -> None:
        """Validate monochromatic text hierarchy tokens."""
        assert "--text-primary: #f4f4f6" in css_content.lower()
        assert "--text-secondary: #9e9ead" in css_content.lower()
        assert "--text-muted: #636a7b" in css_content.lower()

    def test_micro_radii_tokens(self, css_content: str) -> None:
        """Validate 0px sharp panes, 4px micro tags/buttons, and 6px modals."""
        assert "--radius-sharp: 0px" in css_content
        assert "--radius-micro: 4px" in css_content
        assert "--radius-component: 6px" in css_content

        # Anti-slop: Ensure no large pill radii (9999px)
        assert "9999px" not in css_content
        assert "border-radius: 50%" not in css_content or ".status-dot" in css_content

    def test_wcag_contrast_compliance(self) -> None:
        """Assert all foreground text tokens pass WCAG 2.2 AA / AAA against canvas #090A0C."""
        canvas = "#090A0C"

        # Primary text: requires AAA (>= 7.0:1)
        cr_primary = calculate_contrast_ratio("#F4F4F6", canvas)
        assert cr_primary >= 7.0, f"Primary text contrast {cr_primary:.2f}:1 fails AAA (>= 7.0:1)"

        # Secondary text: requires AA (>= 4.5:1)
        cr_sec = calculate_contrast_ratio("#9E9EAD", canvas)
        assert cr_sec >= 4.5, f"Secondary text contrast {cr_sec:.2f}:1 fails AA (>= 4.5:1)"

        # Swiss White CTA: requires AAA (>= 7.0:1)
        cr_white = calculate_contrast_ratio("#FFFFFF", canvas)
        assert cr_white >= 7.0, f"White CTA contrast {cr_white:.2f}:1 fails AAA (>= 7.0:1)"

        # Synapse Blue: requires AAA (>= 7.0:1)
        cr_blue = calculate_contrast_ratio("#38BDF8", canvas)
        assert cr_blue >= 7.0, f"Synaptic blue contrast {cr_blue:.2f}:1 fails AAA (>= 7.0:1)"

        # Git Added Text: requires AA (>= 4.5:1)
        cr_added = calculate_contrast_ratio("#22C55E", canvas)
        assert cr_added >= 4.5, f"Git added contrast {cr_added:.2f}:1 fails AA (>= 4.5:1)"

        # Git Removed Text: requires AA (>= 4.5:1)
        cr_removed = calculate_contrast_ratio("#F43F5E", canvas)
        assert cr_removed >= 4.5, f"Git removed contrast {cr_removed:.2f}:1 fails AA (>= 4.5:1)"

        # Git Staged Text: requires AAA (>= 7.0:1)
        cr_staged = calculate_contrast_ratio("#F59E0B", canvas)
        assert cr_staged >= 7.0, f"Git staged contrast {cr_staged:.2f}:1 fails AAA (>= 7.0:1)"

    def test_font_face_local_urls_only(self, css_content: str) -> None:
        """@font-face definitions must strictly point to local ./fonts/ woff2 files."""
        font_urls = re.findall(r"url\(([^)]+)\)", css_content)
        assert len(font_urls) >= 3, "Expected at least 3 local font-face URLs"
        for url in font_urls:
            clean_url = url.strip("\"' ")
            assert not clean_url.startswith(("http://", "https://", "//")), (
                f"External font URL found: {clean_url}"
            )
            assert "fonts/" in clean_url and clean_url.endswith(".woff2"), (
                f"Font URL must point to local .woff2: {clean_url}"
            )

    def test_anti_slop_constraints(self, css_content: str) -> None:
        """Enforce zero backdrop-filter blur and zero purple-to-blue gradients."""
        assert "backdrop-filter" not in css_content.lower()
        assert "linear-gradient(to right, #6" not in css_content.lower()
        assert "@media (prefers-reduced-motion: reduce)" in css_content


class TestSecurityHeadersAndCsp:
    """Tests verifying _headers definitions and Starlette security header injection."""

    def test_headers_file_exists_and_valid(self, ui_dir: Path) -> None:
        """synapse/ui/_headers must exist and contain strict CSP restrictions."""
        headers_file = ui_dir / "_headers"
        assert headers_file.is_file(), "synapse/ui/_headers is missing"
        content = headers_file.read_text(encoding="utf-8")

        assert "Content-Security-Policy:" in content
        assert "default-src 'self'" in content
        assert "script-src 'self'" in content
        assert "font-src 'self'" in content
        assert "connect-src 'self'" in content
        assert "http://localhost:*" in content
        assert "http://127.0.0.1:*" in content
        assert "frame-ancestors 'none'" in content

        assert "X-Content-Type-Options: nosniff" in content
        assert "X-Frame-Options: DENY" in content
        assert "Referrer-Policy: strict-origin-when-cross-origin" in content

    def test_starlette_injects_security_headers_on_root(self, client: TestClient) -> None:
        """Starlette server must deliver CSP and security headers on GET /."""
        res = client.get("/")
        assert res.status_code == 200

        headers = res.headers
        assert "content-security-policy" in headers
        csp = headers["content-security-policy"]
        assert "default-src 'self'" in csp
        assert "script-src 'self'" in csp
        assert "font-src 'self'" in csp
        assert "localhost" in csp

        assert headers.get("x-content-type-options") == "nosniff"
        assert headers.get("x-frame-options") == "DENY"
        assert headers.get("referrer-policy") == "strict-origin-when-cross-origin"

    def test_starlette_injects_security_headers_on_static_files(self, client: TestClient) -> None:
        """Starlette server must deliver security headers on static CSS and JS requests."""
        res_css = client.get("/css/style.css")
        assert res_css.status_code == 200
        assert "content-security-policy" in res_css.headers
        assert res_css.headers.get("x-content-type-options") == "nosniff"

        res_js = client.get("/js/app.js")
        assert res_js.status_code == 200
        assert "content-security-policy" in res_js.headers


class TestBundledFontAssets:
    """Tests verifying offline bundled .woff2 font assets and server delivery."""

    def test_font_files_exist_locally(self, ui_dir: Path) -> None:
        """Verify woff2 font files exist in synapse/ui/fonts for each family."""
        fonts_dir = ui_dir / "fonts"
        assert fonts_dir.is_dir(), "synapse/ui/fonts directory is missing"

        # Check font files
        expected_fonts = [
            "InstrumentSans-Variable.woff2",
            "PlusJakartaSans-Variable.woff2",
            "GeistMono-Variable.woff2",
        ]
        for font_name in expected_fonts:
            font_path = fonts_dir / font_name
            assert font_path.is_file(), f"Bundled font {font_name} missing from {fonts_dir}"
            assert font_path.stat().st_size > 0, f"Font file {font_name} is empty"

    def test_font_served_by_starlette(self, client: TestClient) -> None:
        """Verify Starlette serves bundled fonts with 200 OK."""
        res = client.get("/fonts/GeistMono-Variable.woff2")
        assert res.status_code == 200
        assert len(res.content) > 0
        assert "content-security-policy" in res.headers
