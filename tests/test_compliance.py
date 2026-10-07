"""
Automated Privacy, Security & Compliance Verification Tests (v1.0.0).

Validates:
- Offline Typography Bundling: Local .woff2 fonts for Instrument Sans, Plus Jakarta Sans,
  and Geist Mono, zero external CDN / Google Fonts network calls (Munich Court Case 3 O 17493/20).
- Content Security Policy & Security Headers: Strict zero-egress headers in _headers file
  and Starlette server middleware (CSP, nosniff, DENY, no-referrer).
- Tailored Policy Pages: Local-first Privacy Policy (/privacy, #/privacy),
  Terms of Service & License (/terms, #/terms), and AI Advisory (/ai-security).
- Footer Status Tray & Hash Router: Status tray links and modal views in index.html and app.js.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from synapse.server import ServerContext
from synapse.ui_server import (
    DEFAULT_SECURITY_HEADERS,
    _load_security_headers_from_file,
    create_ui_app,
)


@pytest.fixture
def ui_dir() -> Path:
    """Path to synapse/ui static assets root."""
    path = Path(__file__).resolve().parent.parent / "synapse" / "ui"
    assert path.is_dir(), f"UI directory not found at {path}"
    return path


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """Starlette test client initialized with clean temporary context."""
    vault = tmp_path / "vault"
    vault.mkdir()
    context = ServerContext(vault_path=vault)
    app = create_ui_app(context=context)
    return TestClient(app)


class TestFontBundlingCompliance:
    """Tests verifying 100% offline font asset bundling and zero Google Fonts egress."""

    def test_font_assets_present(self, ui_dir: Path) -> None:
        """Verify .woff2 font assets for all 3 required font families exist locally."""
        fonts_dir = ui_dir / "fonts"
        assert fonts_dir.is_dir(), "synapse/ui/fonts directory missing"

        required_fonts = [
            # Instrument Sans (Display & Section Headers)
            "InstrumentSans-Variable.woff2",
            "InstrumentSans-Regular.woff2",
            "InstrumentSans-SemiBold.woff2",
            "InstrumentSans-Bold.woff2",
            # Plus Jakarta Sans (Body Prose & UI Labels)
            "PlusJakartaSans-Variable.woff2",
            "PlusJakartaSans-Regular.woff2",
            "PlusJakartaSans-Medium.woff2",
            "PlusJakartaSans-SemiBold.woff2",
            "PlusJakartaSans-Bold.woff2",
            # Geist Mono (Monospace Diffs, Code, Metadata)
            "GeistMono-Variable.woff2",
            "GeistMono-Regular.woff2",
            "GeistMono-Medium.woff2",
            "GeistMono-SemiBold.woff2",
            "GeistMono-Bold.woff2",
        ]

        for font in required_fonts:
            font_path = fonts_dir / font
            assert font_path.is_file(), f"Required font asset missing: {font}"
            assert font_path.stat().st_size > 0, f"Font file {font} is empty"

    def test_css_font_face_relative_paths(self, ui_dir: Path) -> None:
        """Verify CSS @font-face rules use strictly relative paths and zero external URLs."""
        css_file = ui_dir / "css" / "style.css"
        assert css_file.is_file(), "synapse/ui/css/style.css missing"
        css_content = css_file.read_text(encoding="utf-8")

        # Find all url(...) declarations in @font-face
        font_face_blocks = re.findall(r"@font-face\s*\{([^}]+)\}", css_content, re.DOTALL)
        assert len(font_face_blocks) >= 10, "Expected at least 10 @font-face declarations"

        for block in font_face_blocks:
            urls = re.findall(r"url\(([^)]+)\)", block)
            assert len(urls) > 0, f"@font-face block missing src url: {block}"
            for u in urls:
                clean_url = u.strip("\"' ")
                assert not clean_url.startswith(("http://", "https://", "//")), (
                    f"External font URL found in @font-face: {clean_url}"
                )
                assert clean_url.endswith(".woff2"), f"Font must be .woff2 format: {clean_url}"
                assert "fonts/" in clean_url, (
                    f"Font URL must point to local fonts folder: {clean_url}"
                )

    def test_zero_external_network_references_across_ui_assets(self, ui_dir: Path) -> None:
        """
        Audit all static assets to verify zero external calls to Google Fonts or CDNs.

        Complying with Munich Regional Court ruling (Case 3 O 17493/20).
        """
        prohibited_domains = [
            "fonts.googleapis.com",
            "fonts.gstatic.com",
            "cdnjs.cloudflare.com",
            "cdn.jsdelivr.net",
            "unpkg.com",
            "google-analytics.com",
            "googletagmanager.com",
            "plausible.io",
            "mixpanel.com",
            "segment.com",
            "sentry.io",
        ]

        text_extensions = {".html", ".css", ".js", "_headers"}

        for file_path in ui_dir.rglob("*"):
            if not file_path.is_file():
                continue
            if file_path.suffix in text_extensions or file_path.name in text_extensions:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
                for domain in prohibited_domains:
                    rel_p = file_path.relative_to(ui_dir)
                    assert domain not in content, (
                        f"Prohibited external domain '{domain}' found in file {rel_p}"
                    )

    def test_server_serves_local_fonts(self, client: TestClient) -> None:
        """Verify Starlette server delivers local bundled fonts with 200 OK and security headers."""
        sample_fonts = [
            "/fonts/InstrumentSans-Variable.woff2",
            "/fonts/PlusJakartaSans-Variable.woff2",
            "/fonts/GeistMono-Variable.woff2",
        ]
        for font_route in sample_fonts:
            res = client.get(font_route)
            assert res.status_code == 200, f"Failed to serve font {font_route}: {res.status_code}"
            assert len(res.content) > 0
            assert "content-security-policy" in res.headers
            assert res.headers.get("x-content-type-options") == "nosniff"


class TestSecurityHeadersCompliance:
    """Tests verifying strict zero-egress Content Security Policy and HTTP security headers."""

    def test_headers_file_directives(self, ui_dir: Path) -> None:
        """Verify synapse/ui/_headers defines strict CSP and security headers."""
        headers_file = ui_dir / "_headers"
        assert headers_file.is_file(), "synapse/ui/_headers is missing"
        content = headers_file.read_text(encoding="utf-8")

        # Required CSP directives
        assert "Content-Security-Policy:" in content
        assert "default-src 'self'" in content
        assert "script-src 'self'" in content
        assert "style-src 'self' 'unsafe-inline'" in content
        assert "font-src 'self'" in content
        assert "img-src 'self' data:" in content
        assert "connect-src 'self' http://localhost:* http://127.0.0.1:*" in content
        assert "frame-ancestors 'none'" in content

        # Required Security Headers
        assert "X-Content-Type-Options: nosniff" in content
        assert "X-Frame-Options: DENY" in content
        assert "Referrer-Policy: no-referrer" in content

    def test_default_security_headers_dict(self) -> None:
        """Verify DEFAULT_SECURITY_HEADERS dictionary contains strict required values."""
        csp = DEFAULT_SECURITY_HEADERS.get("Content-Security-Policy", "")
        assert "default-src 'self'" in csp
        assert "script-src 'self'" in csp
        assert "font-src 'self'" in csp
        assert "connect-src 'self' http://localhost:* http://127.0.0.1:*" in csp
        assert "frame-ancestors 'none'" in csp

        assert DEFAULT_SECURITY_HEADERS.get("X-Content-Type-Options") == "nosniff"
        assert DEFAULT_SECURITY_HEADERS.get("X-Frame-Options") == "DENY"
        assert DEFAULT_SECURITY_HEADERS.get("Referrer-Policy") == "no-referrer"

    def test_starlette_responses_inject_security_headers(self, client: TestClient) -> None:
        """Verify Starlette server injects strict headers across all core routes."""
        test_endpoints = [
            "/",
            "/privacy",
            "/terms",
            "/ai-security",
            "/api/status",
            "/css/style.css",
            "/js/app.js",
        ]

        for ep in test_endpoints:
            res = client.get(ep)
            assert res.status_code == 200, f"Endpoint {ep} returned status {res.status_code}"
            headers = res.headers

            # CSP checks
            assert "content-security-policy" in headers, f"Missing CSP on {ep}"
            csp = headers["content-security-policy"]
            assert "default-src 'self'" in csp
            assert "script-src 'self'" in csp
            assert "font-src 'self'" in csp
            assert "frame-ancestors 'none'" in csp
            assert "http://localhost:*" in csp or "localhost" in csp

            # Security headers
            assert headers.get("x-content-type-options") == "nosniff", f"Missing nosniff on {ep}"
            assert headers.get("x-frame-options") == "DENY", f"Missing X-Frame-Options on {ep}"
            assert headers.get("referrer-policy") == "no-referrer", (
                f"Referrer-Policy not no-referrer on {ep}"
            )

    def test_load_security_headers_parser(self, ui_dir: Path) -> None:
        """Verify _load_security_headers_from_file accurately parses _headers file."""
        parsed = _load_security_headers_from_file(ui_dir / "_headers")
        assert "Content-Security-Policy" in parsed
        assert "X-Content-Type-Options" in parsed
        assert parsed["X-Content-Type-Options"] == "nosniff"
        assert parsed["X-Frame-Options"] == "DENY"
        assert parsed["Referrer-Policy"] == "no-referrer"


class TestPolicyPagesCompliance:
    """Tests verifying tailored policy pages (Privacy Policy, Terms of Service, AI Advisory)."""

    def test_policy_html_files_exist(self, ui_dir: Path) -> None:
        """Verify static policy documents exist in synapse/ui/."""
        assert (ui_dir / "privacy.html").is_file(), "privacy.html is missing"
        assert (ui_dir / "terms.html").is_file(), "terms.html is missing"
        assert (ui_dir / "ai-security.html").is_file(), "ai-security.html is missing"

    def test_privacy_policy_content(self, ui_dir: Path) -> None:
        """Verify Privacy Policy covers all required disclosures and purge instructions."""
        content = (ui_dir / "privacy.html").read_text(encoding="utf-8")

        # 1. Local-first architecture declaration
        assert "local-first" in content.lower()
        assert "no central cloud" in content.lower() or "no central" in content.lower()

        # 2. Zero telemetry disclosure
        assert "zero telemetry" in content.lower()

        # 3. Local database paths
        assert "~/.synapse/graph.db" in content
        assert "~/.synapse/lancedb/" in content
        assert "~/.synapse/ledger.jsonl" in content
        assert "vault_path" in content

        # 4. BYOK cloud boundary explanation
        assert "bring-your-own-key" in content.lower() or "byok" in content.lower()
        assert "ollama" in content.lower()

        # 5. Data deletion and purge instructions
        assert "synapse purge" in content
        assert "git branch -D" in content

        # 6. Browser storage
        assert "localstorage" in content.lower()

    def test_terms_of_service_content(self, ui_dir: Path) -> None:
        """Verify Terms of Service contains Apache-2.0, review responsibility, and warranty."""
        content = (ui_dir / "terms.html").read_text(encoding="utf-8")

        # 1. Apache-2.0 open-source grant
        assert "apache" in content.lower() and "2.0" in content
        assert "WantedChip" in content

        # 2. Git merge review responsibility disclaimer
        assert "review authority" in content.lower() or "review" in content.lower()
        assert "backup" in content.lower()
        assert ".synapse/worktree" in content

        # 3. "As-Is" warranty disclaimer
        assert "as is" in content.lower() or "as-is" in content.lower()
        assert "without warranties" in content.lower()

    def test_ai_security_advisory_content(self, ui_dir: Path) -> None:
        """Verify AI Advisory covers protecting API keys, cloud bounds, and exclusions."""
        content = (ui_dir / "ai-security.html").read_text(encoding="utf-8")

        # 1. Protecting API keys
        assert "api key" in content.lower()
        assert "never commit" in content.lower()
        assert "claude_desktop.json" in content

        # 2. Cloud model transmission boundaries
        assert "search_vault" in content
        assert "ollama" in content.lower()

        # 3. Excluding confidential notes
        assert "synapse.yaml" in content
        assert "exclude_folders" in content
        assert "synapse_ignore: true" in content

    def test_starlette_serves_policy_pages(self, client: TestClient) -> None:
        """Verify Starlette serves /privacy, /terms, and /ai-security with 200 OK."""
        res_priv = client.get("/privacy")
        assert res_priv.status_code == 200
        assert "Privacy Policy" in res_priv.text
        assert "synapse purge" in res_priv.text

        res_terms = client.get("/terms")
        assert res_terms.status_code == 200
        assert "Terms of Service" in res_terms.text
        assert "Apache" in res_terms.text

        res_sec = client.get("/ai-security")
        assert res_sec.status_code == 200
        assert "AI" in res_sec.text
        assert "API" in res_sec.text

        # Verify alias /ai-advisory works
        res_adv = client.get("/ai-advisory")
        assert res_adv.status_code == 200
        assert "AI" in res_adv.text


class TestFooterAndClientRouterCompliance:
    """Tests verifying footer status tray placement and client-side hash routing."""

    def test_footer_placement_in_index_html(self, ui_dir: Path) -> None:
        """Verify footer status tray contains required badges, policy links, and Apache 2.0."""
        index_file = ui_dir / "index.html"
        assert index_file.is_file(), "index.html missing"
        content = index_file.read_text(encoding="utf-8")

        # Status tray container
        assert 'id="status-tray"' in content
        assert "localhost:8765" in content
        assert "HEAD:" in content

        # Required policy links
        assert 'href="#/privacy"' in content or 'href="/privacy"' in content
        assert 'href="#/terms"' in content or 'href="/terms"' in content
        assert 'href="#/ai-security"' in content or 'href="/ai-security"' in content
        assert "Apache 2.0" in content

        # Modal view markup
        assert 'id="policy-modal-overlay"' in content
        assert 'id="policy-modal-title"' in content
        assert 'id="policy-modal-content"' in content
        assert 'id="btn-close-policy"' in content

    def test_client_router_hash_support_in_app_js(self, ui_dir: Path) -> None:
        """Verify app.js includes hash router and policy handlers for policy routes."""
        app_js = ui_dir / "js" / "app.js"
        assert app_js.is_file(), "synapse/ui/js/app.js missing"
        content = app_js.read_text(encoding="utf-8")

        # Hash router and policy functions
        assert "openPolicyModal" in content
        assert "closePolicyModal" in content
        assert "handleHashRoute" in content
        assert "hashchange" in content

        # Policy keys supported
        assert "privacy" in content
        assert "terms" in content
        assert "ai-security" in content

        # Policy content contains purge instructions and architecture
        assert "synapse purge" in content
        assert "~/.synapse/lancedb/" in content
        assert "WantedChip" in content
