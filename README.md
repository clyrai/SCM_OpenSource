# SCM: Sleep-Consolidated Memory

SCM is plug-and-play lifecycle memory for AI agents.

Most memory layers store facts and retrieve them later. SCM keeps that simple
surface, then adds the human-like part that normal retrieval misses: memory can
sleep, consolidate, forget stale noise, preserve current facts through
contradictions, discover schemas, and wake with a summary of what changed.

## Try It In 60 Seconds

```bash
python -m venv .venv
source .venv/bin/activate
pip install scm-memory
scm demo
```

Open the printed local URL, add a few facts, run sleep, and read the wake
summary. No OpenAI key, hosted account, or vector database is required for the
first run.

Check your install:

```bash
scm doctor
```

## Use SCM In Your App

```python
from scm import SCMEngine

memory = SCMEngine(session_id="demo", sandbox=True, offline=True)

memory.add_memory("The user is building a lifecycle-memory product.")
memory.add_memory("The product must stay local-first and plug-and-play.")
memory.sleep("deep")

result = memory.search_memory("what is the user building?")
print(result["memories"][0]["description"])

print(memory.wake_summary()["narrative"])
```

## Universal Five-Tool Contract

SCM exposes the same contract through Python, CLI, REST, MCP, JavaScript, and
LangChain/LangGraph:

| Tool | Purpose |
|---|---|
| `add_memory` | Store a fact, event, preference, or observation. |
| `search_memory` | Retrieve memories by associative recall. |
| `sleep` | Run consolidation, schema extraction, forgetting, contradiction handling, and curiosity. |
| `wake_summary` | Report what changed during idle/sleep time. |
| `forget` | Suppress a specific memory by id. |

`consolidate` remains a backward-compatible alias for `sleep`.

## Product Surfaces

```bash
scm demo
scm chat
scm serve --host 127.0.0.1 --port 8000
scm mcp
scm sleep --mode deep
scm wake-summary --hours 24
```

Python:

```python
from scm import SCMClient, SCMEngine
```

REST:

```bash
curl -s http://127.0.0.1:8000/v1/tools?format=openai
```

JavaScript:

```bash
npm install scm-memory
```

```js
import { SCM } from "scm-memory";

const scm = new SCM({ baseUrl: "http://localhost:8000/v1", userId: "demo" });
await scm.addMemory("The user likes concise technical answers.");
const recall = await scm.searchMemory("communication preference");
console.log(recall.memories);
```

MCP:

```bash
scm mcp
```

Use it with Claude Desktop, Cursor, VS Code, or any MCP-compatible agent.

## Release Qualification

Before publishing a package, run the credential-free product gate:

```bash
venv/bin/python scripts/run_product_qualification.py
```

It runs the full regression suite, builds and installs the wheel outside the
repository, verifies REST state survives a server restart, and exercises the
live JavaScript SDK. The exact release contract is in
[docs/QUALITY_GATES.md](docs/QUALITY_GATES.md).

## Optional Provider Quality

SCM does not require a cloud key for the local-first path. When you want
OpenAI or another OpenAI-compatible extraction provider, install the optional
client and configure it in the shell:

```bash
pip install "scm-memory[llm]"
export LLM_PROVIDER=openai
export OPENAI_API_KEY=...
```

To allow bounded curiosity-gap filling during sleep, opt in separately because
it uses the configured provider:

```bash
export CURIOSITY_ENGINE_ENABLED=true
export CURIOSITY_LLM_SOURCE_ENABLED=true
```

Never pass a key as a CLI argument or store one in repository files.

## What SCM Is Not

SCM is not a vector database wrapper, not a chatbot UI, and not a claim that
sleep-style memory wins every retrieval task. Retrieval systems remain strong
for fixed snapshot lookup. SCM targets lifecycle workloads: interference,
contradiction, schema discovery, curiosity gaps, and wake summaries after idle
time.

## Docs

- [Getting Started](docs/GETTING_STARTED.md)
- [Product Thesis](docs/PRODUCT.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Integrations](docs/INTEGRATIONS.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Artifacts](docs/ARTIFACTS.md)

## Research

The paper is proof for the product, not the first-use path.

- Paper: [research/SCM_Final_Paper.pdf](research/SCM_Final_Paper.pdf)
- Reproducibility: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
- Release artifacts: [GitHub Releases](https://github.com/clyrai/SCM_OpenSource/releases)

## Citation

```bibtex
@techreport{shinde2026scm,
  title = {SCM: Lifecycle Memory for Language Agents},
  author = {Saish Shinde},
  institution = {Clyrai IP Studio},
  year = {2026},
  month = {July},
  url = {https://github.com/clyrai/SCM_OpenSource}
}
```

## License

[MIT](LICENSE)
