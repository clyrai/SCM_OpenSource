from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag

from src.cloud import accounts


pytestmark = [pytest.mark.production, pytest.mark.security]
ROOT = Path(__file__).resolve().parents[2]


SECRET_PATTERNS = {
    "OpenAI token": re.compile(rb"sk-(?:proj-)?[A-Za-z0-9_-]{24,}"),
    "PyPI token": re.compile(rb"pypi-[A-Za-z0-9_-]{40,}"),
    "npm token": re.compile(rb"npm_[A-Za-z0-9]{30,}"),
    "GitHub token": re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}"),
    "private key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def test_no_live_secret_patterns_in_tracked_files():
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT
    ).split(b"\0")
    findings = []
    for raw_name in tracked:
        if not raw_name:
            continue
        path = ROOT / os.fsdecode(raw_name)
        try:
            data = path.read_bytes()
        except (OSError, IsADirectoryError):
            continue
        for label, pattern in SECRET_PATTERNS.items():
            match = pattern.search(data)
            if match:
                line = data.count(b"\n", 0, match.start()) + 1
                findings.append(f"{path.relative_to(ROOT)}:{line}: {label}")
    assert findings == [], "\n".join(findings)


def test_byok_encryption_is_randomized_authenticated_and_tamper_evident(monkeypatch):
    monkeypatch.setenv("SCM_CLOUD_SECRET_KEY", "qualification-secret-key-with-at-least-32-chars")
    plaintext = "provider-token-that-must-remain-secret"
    first = accounts._encrypt(plaintext)
    second = accounts._encrypt(plaintext)

    assert first.startswith("v1:")
    assert first != second
    assert accounts._decrypt(first) == plaintext

    replacement = "A" if first[-1] != "A" else "B"
    tampered = first[:-1] + replacement
    with pytest.raises((InvalidTag, ValueError)):
        accounts._decrypt(tampered)


def test_wildcard_cors_never_allows_browser_credentials():
    from src.api.main import app

    cors = next(
        middleware
        for middleware in app.user_middleware
        if middleware.cls.__name__ == "CORSMiddleware"
    )
    assert cors.kwargs["allow_origins"] == ["*"]
    assert cors.kwargs["allow_credentials"] is False


def test_invalid_bearer_is_not_echoed_in_error(product_client, monkeypatch):
    token = "scm_live_attacker_supplied_secret_material"
    monkeypatch.setenv("SCM_CLOUD_AUTH", "1")
    response = product_client.post(
        "/v1/memories",
        headers={"Authorization": f"Bearer {token}"},
        json={"text": "hello"},
    )
    assert response.status_code == 401
    assert token not in response.text


def test_cli_health_output_reports_presence_without_printing_credentials(tmp_path):
    secret = "qualification-secret-never-print-this"
    env = os.environ.copy()
    env.update(
        {
            "OPENAI_API_KEY": secret,
            "SCM_DATA_DIR": str(tmp_path / "doctor"),
            "LLM_PROVIDER": "",
            "SCM_EMBEDDING_BACKEND": "hash",
        }
    )
    result = subprocess.run(
        [sys.executable, "-m", "src.cli.main", "doctor", "--json"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert secret not in result.stdout
    assert '"openai": true' in result.stdout.lower()
