# Getting Started With SCM

SCM is a local-first lifecycle memory runtime. The fastest path is the local
demo; the product integration path is the same five-tool contract through
Python, REST, MCP, JavaScript, or LangChain.

## 1. Local Demo

```bash
python -m venv .venv
source .venv/bin/activate
pip install scm-memory
scm demo
```

`scm demo` defaults to offline/hash mode unless `LLM_PROVIDER` or
`SCM_EMBEDDING_BACKEND` is already configured. It prints the local URL, data
directory, active mode, and the lifecycle steps to try.

Before debugging anything else, run:

```bash
scm doctor
```

## 2. Python SDK

```python
from scm import SCMEngine

memory = SCMEngine(session_id="quickstart", sandbox=True, offline=True)

memory.add_memory("The user is building SCM into a product.")
memory.add_memory("The product should be plug-and-play but preserve lifecycle memory.")

print(memory.search_memory("what is the product direction?")["memories"])

memory.sleep("deep")
print(memory.wake_summary()["narrative"])
```

Use `offline=True` for no-key local tests. Remove it when you configure a real
extractor or embedding backend.

## 3. REST And MCP Server

```bash
scm serve --host 127.0.0.1 --port 8000
```

REST health and tool list:

```bash
curl -s http://127.0.0.1:8000/v1/health
curl -s http://127.0.0.1:8000/v1/tools?format=openai
```

MCP:

```bash
scm mcp
```

The same five tools are exposed everywhere: `add_memory`, `search_memory`,
`sleep`, `wake_summary`, and `forget`.

## Optional Provider Quality

SCM does not require OpenAI for first use. Provider keys are optional quality
upgrades and should be exported only in the shell:

```bash
pip install "scm-memory[llm]"
export LLM_PROVIDER=openai
export OPENAI_API_KEY=...
```

To let sleep fill bounded curiosity gaps with that provider, opt in separately:

```bash
export CURIOSITY_ENGINE_ENABLED=true
export CURIOSITY_LLM_SOURCE_ENABLED=true
```

Do not pass API keys as CLI arguments and do not store them in repository files.
