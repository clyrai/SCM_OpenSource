from __future__ import annotations

import json
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from pathlib import Path

import jsonschema
import pytest

from scm import SCMClient, SCMEngine, __version__
from src.api.main import app
from src.integrations import memories_api
from src.integrations.tools import TOOLS, export_openapi_spec


pytestmark = pytest.mark.production
ROOT = Path(__file__).resolve().parents[2]
CANONICAL_TOOLS = ["add_memory", "search_memory", "sleep", "wake_summary", "forget"]


def test_version_is_identical_across_every_public_surface():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_json = json.loads((ROOT / "sdk/js/package.json").read_text(encoding="utf-8"))
    openapi = export_openapi_spec()

    assert pyproject["project"]["version"] == __version__
    assert package_json["version"] == __version__
    assert app.version == __version__
    assert openapi["info"]["version"] == __version__


def test_public_python_api_does_not_require_src_imports():
    assert SCMEngine.__module__.startswith("scm.")
    assert SCMClient.__name__ == "SCMClient"


def test_tool_schemas_are_closed_valid_and_examples_conform():
    assert [tool.name for tool in TOOLS] == CANONICAL_TOOLS
    for tool in TOOLS:
        jsonschema.Draft202012Validator.check_schema(tool.input_schema)
        assert tool.input_schema["additionalProperties"] is False
        validator = jsonschema.Draft202012Validator(tool.input_schema)
        for example in tool.examples:
            validator.validate(example)


def test_exported_openapi_points_only_to_real_rest_operations():
    spec = export_openapi_spec(server_url="http://127.0.0.1:8000")
    operations = {
        operation["operationId"]: (method, path)
        for path, methods in spec["paths"].items()
        for method, operation in methods.items()
    }
    assert operations == {
        "add_memory": ("post", "/v1/memories"),
        "search_memory": ("post", "/v1/memories/search"),
        "sleep": ("post", "/v1/memories/sleep"),
        "wake_summary": ("get", "/v1/wake-summary"),
        "forget": ("delete", "/v1/memories/{memory_id}"),
    }
    app_operations = {
        (method.lower(), path)
        for path, methods in app.openapi()["paths"].items()
        for method in methods
        if method.lower() in {"get", "post", "put", "patch", "delete"}
    }
    for method, path in operations.values():
        assert (method, path) in app_operations


def test_rest_lifecycle_survives_engine_pool_restart(product_client):
    user_id = "restart-proof-user"
    sentinel = "My recovery phrase is cobalt observatory 7319."
    added = product_client.post(
        "/v1/memories",
        json={"user_id": user_id, "text": sentinel, "sync": True},
    )
    assert added.status_code == 200, added.text
    assert added.json()["ok"] is True

    assert memories_api.close_pool(timeout=10.0) is True

    found = product_client.post(
        "/v1/memories/search",
        json={
            "user_id": user_id,
            "query": "What is my recovery phrase?",
            "wait_for_pending": True,
        },
    )
    assert found.status_code == 200, found.text
    payload = found.json()
    rendered = json.dumps(payload, ensure_ascii=False).lower()
    assert "cobalt observatory 7319" in rendered


def test_forget_is_durable_across_restart(product_client):
    user_id = "durable-forget-user"
    added = product_client.post(
        "/v1/memories",
        json={"user_id": user_id, "text": "My temporary code is AX-991.", "sync": True},
    ).json()
    memory_id = added["memory_id"]
    deleted = product_client.delete(
        f"/v1/memories/{memory_id}", params={"user_id": user_id}
    )
    assert deleted.status_code == 200
    assert deleted.json()["ok"] is True

    memories_api.close_pool(timeout=10.0)
    found = product_client.post(
        "/v1/memories/search",
        json={"user_id": user_id, "query": "AX-991", "wait_for_pending": True},
    )
    assert found.status_code == 200
    assert "ax-991" not in json.dumps(found.json().get("memories", [])).lower()
