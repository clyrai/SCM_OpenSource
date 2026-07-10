from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def isolated_product_runtime(tmp_path, monkeypatch):
    data_dir = tmp_path / "scm-data"
    monkeypatch.setenv("SCM_DATA_DIR", str(data_dir))
    monkeypatch.setenv("SCM_API_PERSISTENCE", "1")
    monkeypatch.setenv("SCM_AUTO_SLEEP_DISABLE", "1")
    monkeypatch.setenv("IDLE_LEARNER_ENABLED", "false")
    monkeypatch.setenv("LLM_PROVIDER", "")
    monkeypatch.setenv("SCM_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("SCM_CLOUD_AUTH", "0")
    for key in (
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "ANTHROPIC_API_KEY",
        "NPM_TOKEN",
        "TWINE_PASSWORD",
    ):
        monkeypatch.delenv(key, raising=False)

    from src.core import sqlite_db
    from src.integrations import memories_api

    previous_db_path = sqlite_db.DB_PATH
    memories_api.close_pool(timeout=5.0)
    sqlite_db.set_db_path(data_dir / "sleepai.db")

    import src.cloud.accounts as accounts

    accounts._SCHEMA_ENSURED = False
    yield

    memories_api.close_pool(timeout=10.0)
    sqlite_db.set_db_path(previous_db_path)
    importlib.reload(accounts)


@pytest.fixture
def product_client():
    from src.api.main import app

    with TestClient(app) as client:
        yield client
