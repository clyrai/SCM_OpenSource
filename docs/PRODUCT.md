# SCM Product Thesis

SCM is lifecycle memory for agents.

The product is deliberately not another vector database wrapper. A vector
database stores and retrieves. SCM stores and retrieves too, but its defining
behavior happens between interactions: it sleeps, consolidates, forgets,
discovers schemas, resolves contradictions, preserves current facts, and wakes
with a summary.

## Product Promise

Install SCM, attach it to an agent, and give that agent the same memory contract
everywhere:

| Tool | Product behavior |
|---|---|
| `add_memory` | Remember durable facts, observations, preferences, and events. |
| `search_memory` | Recall relevant memories through associative search. |
| `sleep` | Transform memory during idle time. |
| `wake_summary` | Explain what changed while the user was away. |
| `forget` | Suppress memory when it should not be recalled. |

The essence is the lifecycle. If a feature does not help memory evolve over
time, it is supporting infrastructure, not the core product.

## First-Run Principle

SCM must be useful without a cloud key or SCM service:

```python
from scm import SCM

memory = SCM(user_id="alice")
memory.add_memory("Alice prefers concise answers.")
```

OpenAI, DeepSeek, Ollama, sentence-transformers, Postgres, and pgvector are
quality or scale profiles. They are not required for the first successful run.

## What To Preserve

- Local-first data ownership.
- Sleep-time consolidation as a first-class action.
- Wake summaries as the user-visible proof of lifecycle memory.
- Contradiction/current-fact handling instead of stale fact accumulation.
- Schema discovery and curiosity gaps as memory development, not retrieval.
- One five-tool contract across embedded Python, LangChain, CLI, REST, MCP,
  and the remote JavaScript client.

## What To Avoid

- Do not describe SCM as a universal replacement for retrieval.
- Do not make OpenAI a required default.
- Do not hide lifecycle behavior behind generic `save` and `query` examples.
- Do not make the paper the first thing a product user must understand.
