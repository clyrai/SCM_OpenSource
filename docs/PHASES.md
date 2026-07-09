# SCM Phase Map

This file maps the paper's Phase 1-7 architecture to product behavior.

| Phase | Product behavior | Main implementation area |
|---|---|---|
| Phase 1: selective encoding | Decides which user information deserves memory formation. | `src/core/attention_gate.py`, `src/core/value_tagger.py` |
| Phase 2: event binding | Turns turns into event-like memory units with associations. | `src/core/event_compiler.py`, `src/core/association_binder.py` |
| Phase 3: associative retrieval | Recalls through graph activation, exact facts, lexical cues, and vectors. | `src/retrieval/`, `src/chat/memory_retriever.py` |
| Phase 4: sleep consolidation | Replays and consolidates recent experience into more stable memory. | `src/sleep/`, `src/chat/engine.py` |
| Phase 5: adaptive forgetting | Suppresses low-value or stale traces without treating forgetting as failure. | `src/sleep/forgetting.py`, `src/sleep/forgetting_dynamics.py` |
| Phase 6: contradiction/versioning | Preserves current facts while keeping lineage for prior facts. | `src/core/current_fact_ledger.py`, `src/core/long_term_memory.py` |
| Phase 7: autonomous lifecycle | Learns during idle time through schemas, summaries, curiosity, and policy gates. | `src/lifecycle/`, `src/integrations/mcp_server.py` |

## User-Visible Result

The phases are not exposed as separate user APIs. They combine behind the five
tools:

- `add_memory` activates selective encoding and event binding.
- `search_memory` activates associative retrieval and current-fact handling.
- `sleep` activates consolidation, forgetting, schemas, contradictions, and curiosity.
- `wake_summary` exposes the lifecycle layer to the user.
- `forget` gives users an explicit deletion/suppression primitive.

## Engineering Principle

The product should preserve the phase system internally while keeping the public
interface small. Users should not need to understand all seven phases before
they can install SCM and get useful memory behavior.
