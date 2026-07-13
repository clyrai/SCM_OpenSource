# SCM Architecture

SCM is an embedded memory runtime inside the agent process. The agent keeps its
normal LLM, tools, prompts, and application logic; SCM owns the memory lifecycle
without requiring a separate SCM service.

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
| Embedded `SCM` and middleware | Bind application identity, automatic recall, ingestion, and the five tools. |
| Remote CLI/API/MCP | Expose the same contract to non-Python or separate-process applications. |
| Chat/runtime engine | Orchestrate encoding, retrieval, response context, sleep, and persistence. |
| Wake substrate | Working memory, value tagging, event compilation, association binding, and retrieval. |
| Sleep substrate | NREM consolidation, REM schema extraction, adaptive forgetting, and summaries. |
| Lifecycle layer | Idle learner, cross-session pool, curiosity, circadian policy, and crash-safe state. |
| Storage | Atomic lifecycle snapshot v2 locally; PostgreSQL for multi-process and multi-host deployments. |

## Identity and Concurrency

`SCM(user_id=...)` binds one identity. Multi-user services create one
`SCM(namespace=...)` and pass `SCMContext` on each invocation. Identity never
appears in the model-visible tool schemas. Per-user locks serialize mutations,
while different users can proceed concurrently. PostgreSQL deployments use
advisory locks, revisions, and sleep leases across workers.

## Snapshot V2

The lifecycle snapshot stores concepts, relations, episodes, event and
contradiction lineage, sleep history, wake summaries, activity state, and
idempotency records. Local commits use checksums and atomic replacement;
corrupt snapshots are quarantined while the last known-good state is retained.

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
