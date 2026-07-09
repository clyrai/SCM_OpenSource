import assert from "node:assert/strict";
import test from "node:test";

import { SCM, SCMError } from "./index.js";

function mockFetch(handler) {
  const calls = [];
  globalThis.fetch = async (url, init = {}) => {
    calls.push({
      url: url.toString(),
      method: init.method || "GET",
      body: init.body ? JSON.parse(init.body) : undefined,
      headers: init.headers || {},
    });
    return handler(calls.at(-1));
  };
  return calls;
}

function jsonResponse(payload, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return payload;
    },
    async text() {
      return JSON.stringify(payload);
    },
  };
}

test("sleep uses the canonical REST endpoint", async () => {
  const calls = mockFetch(() => jsonResponse({ ok: true }));
  const scm = new SCM({ baseUrl: "http://127.0.0.1:8000/v1", userId: "alice" });

  await scm.sleep("deep");

  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "http://127.0.0.1:8000/v1/memories/sleep");
  assert.equal(calls[0].method, "POST");
  assert.deepEqual(calls[0].body, { user_id: "alice", mode: "deep" });
});

test("consolidate remains an alias for sleep", async () => {
  const calls = mockFetch(() => jsonResponse({ ok: true }));
  const scm = new SCM({ baseUrl: "http://127.0.0.1:8000/v1", userId: "alice" });

  await scm.consolidate("micro");

  assert.equal(calls[0].url, "http://127.0.0.1:8000/v1/memories/sleep");
  assert.deepEqual(calls[0].body, { user_id: "alice", mode: "micro" });
});

test("requests include bearer auth when configured", async () => {
  const calls = mockFetch(() => jsonResponse({ ok: true, memories: [] }));
  const scm = new SCM({
    baseUrl: "http://127.0.0.1:8000/v1",
    userId: "alice",
    apiKey: "test-token",
  });

  await scm.searchMemory("lunch");

  assert.equal(calls[0].headers.Authorization, "Bearer test-token");
});

test("non-2xx responses throw SCMError", async () => {
  mockFetch(() => jsonResponse({ detail: "bad" }, 400));
  const scm = new SCM({ baseUrl: "http://127.0.0.1:8000/v1" });

  await assert.rejects(() => scm.health(), SCMError);
});
