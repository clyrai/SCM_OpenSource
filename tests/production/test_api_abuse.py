from __future__ import annotations

import json

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st


pytestmark = [pytest.mark.production, pytest.mark.security]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": None},
        {"text": 42},
        {"text": []},
        {"text": ""},
        {"text": "   "},
        {"text": "ok", "unknown": True},
        {"text": "x" * 65_537},
        {"text": "ok", "user_id": "u" * 257},
        {"text": "ok", "sync": "true"},
    ],
)
def test_add_memory_rejects_malformed_payloads_without_5xx(product_client, payload):
    response = product_client.post("/v1/memories", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": None},
        {"query": 7},
        {"query": ""},
        {"query": "x", "limit": 0},
        {"query": "x", "limit": 51},
        {"query": "x", "limit": "5"},
        {"query": "x", "wait_for_pending": "yes"},
    ],
)
def test_search_rejects_malformed_payloads_without_5xx(product_client, payload):
    response = product_client.post("/v1/memories/search", json=payload)
    assert response.status_code == 422


def test_sleep_and_wake_ranges_are_strict(product_client):
    assert product_client.post(
        "/v1/memories/sleep", json={"mode": "ultra"}
    ).status_code == 422
    assert product_client.get(
        "/v1/wake-summary", params={"since_hours": 100_000}
    ).status_code == 422


def test_request_body_limit_fails_closed(product_client):
    body = json.dumps({"text": "x" * 1_100_000}).encode("utf-8")
    response = product_client.post(
        "/v1/memories",
        content=body,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_unicode_memory_round_trip(product_client):
    text = "姓名是美咲. Cafe preference: creme brulee. Arabic: مرحبا."
    added = product_client.post(
        "/v1/memories",
        json={"user_id": "unicode-user", "text": text, "sync": True},
    )
    assert added.status_code == 200
    found = product_client.post(
        "/v1/memories/search",
        json={"user_id": "unicode-user", "query": "creme brulee", "wait_for_pending": True},
    )
    assert found.status_code == 200
    assert found.json()["ok"] is True


json_scalars = st.one_of(st.none(), st.booleans(), st.integers(), st.floats(allow_nan=False), st.text())
json_values = st.recursive(
    json_scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(st.text(max_size=20), children, max_size=5),
    ),
    max_leaves=15,
)


@given(payload=json_values)
@settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
def test_arbitrary_json_never_turns_client_error_into_server_crash(product_client, payload):
    response = product_client.post("/v1/memories", json=payload)
    assert response.status_code < 500
