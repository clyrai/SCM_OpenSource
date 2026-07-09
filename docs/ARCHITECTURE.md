# SCM Architecture

SCM is a local-first memory runtime that sits beside an agent. The agent keeps
using its normal LLM, tools, prompts, and application logic. SCM owns the memory
lifecycle.

## Product Shape

The stable public contract is five tools:

| Tool | Runtime behavior |
|---|---|
| `add_memory` | Encodes a user fact, event, preference, or observation. |
| `search_memory` | Recalls relevant memory through lexical, exact, graph, and vector channels. |
| `sleep` | Runs consolidation, schema extraction, forgetting, contradiction handling, and curiosity. |
| `wake_summary` | Explains what changed during idle time. |
| `forget` | Suppresses a memory by id. |

`consolidate` remains available as a backward-compatible alias for `sleep`.

## Runtime Layers

SCM is implemented as a layered runtime:

| Layer | Responsibility |
|---|---|
| SDK/CLI/API/MCP | Expose the five-tool contract to applications. |
| Chat/runtime engine | Orchestrate encoding, retrieval, response context, sleep, and persistence. |
| Wake substrate | Working memory, value tagging, event compilation, association binding, and retrieval. |
| Sleep substrate | NREM consolidation, REM schema extraction, adaptive forgetting, and summaries. |
| Lifecycle layer | Idle learner, cross-session pool, curiosity, circadian policy, and crash-safe state. |
| Storage | SQLite by default, optional Postgres/pgvector for larger deployments. |

## Deployment Profiles

SCM is provider-agnostic:

- Offline: heuristic extraction plus local/hash or sentence-transformer embeddings.
- Local LLM: Ollama extraction and embeddings.
- Hybrid: cloud extraction with local embeddings.
- Cloud: OpenAI-compatible extraction and embeddings.

The v1 product target is local-first. Hosted/cloud account features exist, but
they are advanced deployment options, not the primary path.

## Data Ownership

By default SCM stores runtime data under `~/.scm`. Applications can redirect
storage with `SCM_DATA_DIR`. No hosted service is required for the core product.

## Research Boundary

The paper supports a specific product claim: lifecycle memory is a useful
architecture class when the memory state must change while the user is away.
SCM is not positioned as a universal winner over retrieval systems on every
memory task.
