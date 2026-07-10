import assert from "node:assert/strict";

import { SCM } from "../src/index.js";

const baseUrl = process.argv[2];
assert.ok(baseUrl, "usage: node live-smoke.mjs <base-url>");

const scm = new SCM({
  baseUrl,
  userId: `js-live-${process.pid}`,
  timeoutMs: 30_000,
});

const health = await scm.health();
assert.equal(health.ok, true);

const listed = await scm.listTools("openai");
assert.deepEqual(
  listed.tools.map((tool) => tool.function.name),
  ["add_memory", "search_memory", "sleep", "wake_summary", "forget"],
);

const sentinel = "JavaScript live sentinel is indigo 8842.";
assert.equal((await scm.addMemory(sentinel)).ok, true);
assert.equal((await scm.sleep("micro")).ok, true);

const found = await scm.searchMemory("JavaScript live sentinel", 5);
assert.equal(found.ok, true);
assert.match(JSON.stringify(found).toLowerCase(), /indigo 8842/);

const memory = found.memories.find((item) => item.description.includes("indigo 8842"));
assert.ok(memory?.id);
assert.equal((await scm.wakeSummary(24)).ok, true);
assert.equal((await scm.forget(memory.id)).ok, true);

console.log(JSON.stringify({ ok: true, tools: 5, lifecycle: "complete" }));
