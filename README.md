# SCM: Sleep-Consolidated Memory

SCM is a local-first lifecycle memory runtime for AI agents.

Most memory layers store facts and retrieve them later. SCM adds the missing
second half of memory: while the user is away, it can consolidate, forget,
extract schemas, preserve current facts through contradictions, and generate a
wake summary.

The research claim is intentionally narrow: SCM is not a universal replacement
for retrieval systems. It is a product-grade memory runtime for agents whose
memory must change between sessions.

- Paper: [research/SCM_Final_Paper.pdf](research/SCM_Final_Paper.pdf)
- Reproducibility: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
- Artifacts: [docs/ARTIFACTS.md](docs/ARTIFACTS.md)
- License: [MIT](LICENSE)

## Install

```bash
python -m venv venv
source venv/bin/activate
pip install -e .
```

SCM stores local runtime data in `~/.scm` by default. Override with
`SCM_DATA_DIR=/path/to/data`.

## 60-Second Python Quickstart

```python
from scm import SCMEngine

memory = SCMEngine(session_id="demo", sandbox=True, offline=True)

memory.add_memory("My name is Saish.")
memory.add_memory("I work on distributed systems.")
memory.add_memory("Every Sunday I walk by the lake.")

memory.sleep("deep")

result = memory.search_memory("what does the user do for work?")
for item in result["memories"]:
    print(item["description"])

print(memory.wake_summary()["narrative"])
```

Run the packaged example:

```bash
python examples/01_quickstart.py
```

## CLI

```bash
scm doctor
scm demo
scm chat
scm sleep --mode deep
scm wake-summary --hours 24
scm status
scm export memory.json
```

## Run As A Local Memory Server

```bash
scm serve --host 127.0.0.1 --port 8000
```

Then call the universal five-tool API:

```bash
curl -s http://127.0.0.1:8000/v1/health

curl -s -X POST http://127.0.0.1:8000/v1/memories \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"demo","text":"I prefer concise technical answers."}'

curl -s -X POST http://127.0.0.1:8000/v1/memories/search \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"demo","query":"communication preferences","wait_for_pending":true}'
```

## Universal Five-Tool Contract

SCM exposes the same memory contract everywhere:

| Tool | Purpose |
|---|---|
| `add_memory` | Store a fact, event, preference, or observation. |
| `search_memory` | Retrieve memories by associative recall. |
| `sleep` | Force consolidation, schema extraction, adaptive forgetting, and curiosity. |
| `wake_summary` | Report what changed while the user was away. |
| `forget` | Suppress a specific memory by id. |

`consolidate` remains a backward-compatible alias for `sleep`.

Supported surfaces:

- Python SDK: `from scm import SCMEngine`
- CLI: `scm chat`, `scm sleep`, `scm wake-summary`, `scm serve`, `scm mcp`
- REST/OpenAPI: `/v1`
- MCP: Claude Desktop, Cursor, VS Code, custom agents
- JavaScript SDK: `sdk/js`
- LangChain/LangGraph adapters: `src/integrations`

## Release Qualification

Run the credential-free adversarial release gate before publishing either SDK:

```bash
venv/bin/python scripts/run_product_qualification.py
```

It runs the complete regression suite, builds and installs the wheel outside
the repository, kills and restarts the installed server to verify durability,
and exercises the live REST runtime through the JavaScript SDK. See
[docs/QUALITY_GATES.md](docs/QUALITY_GATES.md) for the exact blocking contract.

## MCP

```bash
scm mcp
```

For HTTP transport:

```bash
scm mcp --transport http --host 127.0.0.1 --port 8765
```

## Product And Research Paths

If you want to use SCM in an application, start with:

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/INTEGRATIONS.md](docs/INTEGRATIONS.md)
- [examples/README.md](examples/README.md)

If you want to inspect the paper evidence, start with:

- [docs/PHASES.md](docs/PHASES.md)
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
- [docs/ARTIFACTS.md](docs/ARTIFACTS.md)

## What SCM Is Not

SCM is not a vector database, not a chatbot UI, and not a claim that every
memory workload is a sleep workload. Retrieval systems remain strong for fixed
snapshot lookup. SCM targets lifecycle workloads: interference, contradiction,
schema discovery, curiosity gaps, and wake summaries after idle time.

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

## Contact

Saish Shinde

Clyrai IP Studio

saish.shinde.jb@gmail.com
