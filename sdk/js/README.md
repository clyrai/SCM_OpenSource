# scm-memory JS/TS SDK

Small JavaScript client for the SCM `/v1` REST API. It works in Node 18+,
Bun, Deno, modern browsers, Cloudflare Workers, and Vercel Edge.

The npm package is not published. From an SCM source checkout, install the
remote client directly with `npm install ./sdk/js` or import its source module.
This client requires an SCM REST deployment; it is not the embedded Python
runtime.

Start SCM locally:

```bash
scm serve --host 127.0.0.1 --port 8000
```

Then call the same five tools exposed by Python, REST, MCP, and LangChain.

```js
import { SCM } from "scm-memory";

const scm = new SCM({
  baseUrl: "http://localhost:8000/v1",
  userId: "alice",
});

await scm.addMemory("Alice is allergic to peanuts.");
await scm.addMemory("Alice is planning a Tuesday product launch.");

const result = await scm.searchMemory("what should I remember for lunch?");
console.log(result.memories);

await scm.sleep("deep");
const wake = await scm.wakeSummary(24);
console.log(wake.narrative);
```

## API Surface

```ts
addMemory(text: string, metadata?: object): Promise<AddMemoryResponse>
searchMemory(query: string, limit?: number): Promise<SearchMemoryResponse>
sleep(mode?: "deep" | "micro"): Promise<SleepResponse>
consolidate(mode?: "deep" | "micro"): Promise<SleepResponse> // alias
wakeSummary(sinceHours?: number): Promise<WakeSummaryResponse>
forget(memoryId: string): Promise<ForgetResponse>
listTools(format?: "openai" | "anthropic" | "gemini" | "openapi" | "all"): Promise<unknown>
health(): Promise<HealthResponse>
```

Most callers only need `addMemory` and `searchMemory`. SCM automatically fires
sleep after idle periods; `sleep()` is the manual override when you want a
cycle immediately. `consolidate()` remains as a backward-compatible alias.

## Agent Tool Definitions

```js
const { tools } = await scm.listTools("openai");
```

The returned tool list uses the canonical names:

```text
add_memory
search_memory
sleep
wake_summary
forget
```

## License

MIT.
