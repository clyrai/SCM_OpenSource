# SCM Examples

These examples are intentionally small and product-facing. Each one is expected
to run from an installed `scm-memory` wheel, not only from a source checkout.

| Script | What it verifies | Requires |
|---|---|---|
| [01_quickstart.py](01_quickstart.py) | Offline local memory: add, search, sleep, wake summary. | Nothing. |
| [02_rest_server.py](02_rest_server.py) | Local REST server under `/v1`: health, tools, add/search, sleep, wake summary. | `scm-memory` with server deps. |
| [03_agent_integration.py](03_agent_integration.py) | The agent loop pattern: search before answer, add after turn, sleep between sessions. | Nothing. |

## Run From Source

```bash
python examples/01_quickstart.py
python examples/02_rest_server.py
python examples/03_agent_integration.py
```

## Run From An Installed Wheel

```bash
python -m build --wheel
python -m venv /tmp/scm-example
/tmp/scm-example/bin/pip install dist/scm_memory-*.whl
cd /tmp
/tmp/scm-example/bin/python /path/to/SCM_OpenSource/examples/01_quickstart.py
```

Expected quickstart output includes:

```text
adding memories
running sleep
sleep ok: True schemas=...
searching memory
- ...
wake summary:
...
```

Expected agent integration output includes:

```text
user: Project SCM is a product-grade memory runtime.
agent: ...
wake summary:
...
```

The examples use `offline=True` or hash embeddings where possible, so a first
user can verify SCM without an API key.
