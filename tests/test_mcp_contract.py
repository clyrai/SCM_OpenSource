"""MCP smoke tests for the public SCM five-tool contract."""

from __future__ import annotations

import json
import asyncio

from mcp.types import CallToolRequest, CallToolRequestParams, ListToolsRequest

from src.integrations.mcp_server import UserEnginePool, build_mcp_server


def test_mcp_lists_and_calls_five_tool_contract(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "")
    monkeypatch.setenv("SCM_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("SCM_AUTO_SLEEP_DISABLE", "1")

    asyncio.run(_run_mcp_contract_smoke())


async def _run_mcp_contract_smoke():
    pool = UserEnginePool(auto_sleep=False)
    server = build_mcp_server(pool)

    try:
        list_handler = server.request_handlers[ListToolsRequest]
        listed = await list_handler(ListToolsRequest())
        names = [tool.name for tool in listed.root.tools]
        assert names == ["add_memory", "search_memory", "sleep", "wake_summary", "forget"]

        call_handler = server.request_handlers[CallToolRequest]
        added = await call_handler(
            CallToolRequest(
                params=CallToolRequestParams(
                    name="add_memory",
                    arguments={
                        "user_id": "mcp-contract",
                        "text": "Alice is allergic to peanuts.",
                    },
                )
            )
        )
        added_payload = json.loads(added.root.content[0].text)
        assert added_payload["ok"] is True
        assert added_payload["concepts_added"] >= 1

        searched = await call_handler(
            CallToolRequest(
                params=CallToolRequestParams(
                    name="search_memory",
                    arguments={
                        "user_id": "mcp-contract",
                        "query": "What should Alice avoid for lunch?",
                    },
                )
            )
        )
        search_payload = json.loads(searched.root.content[0].text)
        assert search_payload["ok"] is True

        slept = await call_handler(
            CallToolRequest(
                params=CallToolRequestParams(
                    name="sleep",
                    arguments={"user_id": "mcp-contract", "mode": "micro"},
                )
            )
        )
        sleep_payload = json.loads(slept.root.content[0].text)
        assert sleep_payload["user_id"] == "mcp-contract"

        legacy = await call_handler(
            CallToolRequest(
                params=CallToolRequestParams(
                    name="consolidate",
                    arguments={"user_id": "mcp-contract", "mode": "micro"},
                )
            )
        )
        legacy_payload = json.loads(legacy.root.content[0].text)
        assert legacy_payload["user_id"] == "mcp-contract"
    finally:
        pool.stop()
