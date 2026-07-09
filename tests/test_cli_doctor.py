"""Product doctor checks for optional provider setup."""

import argparse
import json

from src.cli.main import cmd_doctor


def test_doctor_passes_in_offline_mode(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("SCM_DATA_DIR", str(tmp_path / "scm"))

    assert cmd_doctor(argparse.Namespace(json=True)) == 0
    payload = json.loads(capsys.readouterr().out)
    provider = next(check for check in payload["checks"] if check["name"] == "provider_configuration")
    assert provider == {"name": "provider_configuration", "ok": True, "detail": "offline/hash mode"}


def test_doctor_flags_missing_openai_key(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SCM_DATA_DIR", str(tmp_path / "scm"))

    assert cmd_doctor(argparse.Namespace(json=True)) == 1
    payload = json.loads(capsys.readouterr().out)
    provider = next(check for check in payload["checks"] if check["name"] == "provider_configuration")
    assert provider["ok"] is False
    assert "OPENAI_API_KEY" in provider["detail"]
