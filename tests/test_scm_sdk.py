"""Smoke tests for the SCM Python SDK wrapper."""

import importlib.resources as resources

from scm import SCMClient, SCMEngine, list_profiles
from src.integrations.tools import export_all_openai, get_tool


def test_public_sdk_exports_http_client():
    client = SCMClient(user_id="alice", base_url="http://localhost:8000/v1")
    assert client.user_id == "alice"
    assert client.base_url == "http://localhost:8000/v1"


def test_sdk_profiles_exposed():
    profiles = list_profiles()
    assert "chatbot" in profiles
    assert "agent" in profiles
    assert "research" in profiles


def test_sdk_sandbox_export_import_roundtrip():
    engine = SCMEngine(session_id="sdk_test", profile="chatbot", sandbox=True)
    baseline = engine.memory_report()["long_term_memory"]["total_concepts"]

    _, _ = engine.message("My name is Alice.")
    _, _ = engine.message("I live in Seattle.")

    exported = engine.export_memory()
    assert exported["counts"]["concepts"] > 0

    engine.reset(clear_persistence=False)
    post_reset = engine.memory_report()
    assert post_reset["long_term_memory"]["total_concepts"] == baseline

    stats = engine.import_memory(exported, replace_existing=True)
    assert stats["concepts_imported"] == exported["counts"]["concepts"]


def test_sdk_offline_five_tool_contract():
    engine = SCMEngine(session_id="sdk_contract", profile="agent", sandbox=True, offline=True)

    added = engine.add_memory("Alice is allergic to peanuts.")
    assert added["ok"] is True
    assert added["concepts_added"] >= 1
    assert added["concepts_total"] >= 1
    assert added["memory_id"]

    found = engine.search_memory("What should Alice avoid for lunch?")
    assert found["ok"] is True
    assert found["retrieved_count"] >= 1

    slept = engine.sleep("deep")
    assert slept["ok"] is True
    assert slept["mode"] == "deep"

    alias = engine.consolidate("micro")
    assert alias["ok"] is True
    assert alias["mode"] == "micro"

    summary = engine.wake_summary()
    assert summary["ok"] is True
    assert "narrative" in summary

    forgotten = engine.forget(added["memory_id"])
    assert forgotten["ok"] is True


def test_sdk_sleep_extracts_a_recurring_schema_offline():
    engine = SCMEngine(session_id="sdk_schema", profile="agent", sandbox=True, offline=True)

    engine.add_memory("PostgreSQL is our main database.")
    engine.add_memory("PostgreSQL remains the main store for our product.")
    slept = engine.sleep("deep")
    summary = engine.wake_summary()

    assert slept["schemas_formed"] >= 1
    assert summary["schemas_formed"] >= 1
    assert isinstance(summary["insights"][0], dict)
    assert all("stored is a recurring topic" not in str(insight).lower() for insight in summary["insights"])


def test_tool_exports_use_sleep_with_consolidate_alias():
    names = [tool["function"]["name"] for tool in export_all_openai()]
    assert names == ["add_memory", "search_memory", "sleep", "wake_summary", "forget"]
    assert get_tool("sleep") is get_tool("consolidate")


def test_runtime_package_resources_are_addressable():
    locale = resources.files("src.core").joinpath("locales/en.json")
    static = resources.files("src.api").joinpath("static/app.html")
    assert locale.is_file()
    assert static.is_file()
