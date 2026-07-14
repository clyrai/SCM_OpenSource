"""
The five canonical SCM tools, defined once and exported in every popular
function-calling format.

These tool definitions are the single source of truth. The MCP server,
REST API documentation, OpenAI function-calling clients, Anthropic tool
schemas, Gemini function declarations, and ChatGPT Custom GPT OpenAPI
spec all derive from this file.

Five tools, not seven: SCM collapses what other memory layers expose as
add / get / search / update / delete / history / users into "add" and
"search" because the lifecycle machinery handles consolidation
automatically; "sleep" is exposed as a separate tool for callers
who want to force a sleep cycle, and "wake_summary" is the user-visible
report on what was learned during idle time — the SCM-specific hook with
no equivalent in stateless memory libraries.

Each tool definition includes:
    name        — stable identifier
    description — one-liner the LLM uses to choose when to call
    schema      — JSONSchema for the input
    handler     — Python callable; takes a dict, returns a dict

Handlers are pure functions that take an `engine_factory` callable for
test isolation; the integration entry points (MCP server, REST API,
LangChain adapter) inject the engine factory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from ..version import __version__


# ─── Tool definitions ─────────────────────────────────────────────────────


@dataclass
class ToolDef:
    """One SCM tool. The single source of truth for cross-format export."""
    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable[[Dict[str, Any], Any], Dict[str, Any]]
    examples: List[Dict[str, Any]] = field(default_factory=list)


# ─── The five tools ───────────────────────────────────────────────────────


def _add_memory_handler(args: Dict[str, Any], engine: Any) -> Dict[str, Any]:
    """Ingest a fact / observation into long-term memory.

    Pure ingest — does NOT return a generated chat reply. The agent that
    integrated SCM is responsible for generating its own response; SCM
    just remembers what was said.
    """
    text = args.get("text", "").strip()
    if not text:
        return {"ok": False, "error": "text is required"}
    user_id = args.get("user_id") or "default"

    # `replaces_prior=True` (caller-supplied) flips on contradiction
    # versioning: any same-type, semantically-similar concept already in
    # memory will be SUPERSEDED. Caller is responsible for setting this
    # ONLY when the user explicitly corrects a prior fact ("I'm Saish,
    # not Alex") — not when a new speaker takes over the chat ("Hey,
    # I'm Shakira, a friend of the user") and not when a new fact is
    # additive ("I also like tea"). Defaulting to False is the safe
    # behavior; an aggressive default catastrophically wipes the user's
    # data when a friend briefly takes over the chat.
    replaces_prior = bool(args.get("replaces_prior"))
    ltm = getattr(engine, "long_term_memory", None)
    before_ids = set()
    if ltm is not None and hasattr(ltm, "get_all_concepts"):
        try:
            before_ids = {getattr(c, "id", None) for c in ltm.get_all_concepts()}
        except Exception:
            before_ids = set()

    ingest = getattr(engine, "ingest_memory", None)
    if callable(ingest):
        meta = ingest(
            text,
            force_versioning=replaces_prior,
            metadata=args.get("metadata") or {},
        )
    else:
        _response, meta = engine.chat(text, force_versioning=replaces_prior)

    concepts_total = int(meta.get("concepts_total", 0) or 0)
    memory_id = meta.get("last_concept_id")
    if ltm is not None and hasattr(ltm, "get_all_concepts"):
        try:
            after = list(ltm.get_all_concepts())
            concepts_total = len(after)
            new_concepts = [c for c in after if getattr(c, "id", None) not in before_ids]
            if new_concepts:
                memory_id = getattr(new_concepts[-1], "id", None)
        except Exception:
            pass
    return {
        "ok": True,
        "user_id": user_id,
        "concepts_added": int(meta.get("concepts_added", meta.get("user_concepts", 0)) or 0),
        "concepts_total": concepts_total,
        "memory_id": memory_id,
    }


def _iso_or_none(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return value.isoformat()
    except Exception:
        return str(value)


def _search_memory_handler(args: Dict[str, Any], engine: Any) -> Dict[str, Any]:
    """Retrieve memories relevant to a query via the latest hybrid stack.

    Canonical path:
      1) ChatEngine._retrieve_hme() for fused context + confidence stats.
      2) Reconstruct top candidates from the same hybrid channels
         (graph + semantic + lexical + exact) for structured `memories`.
      3) Fallback to direct text search if no candidates survive filtering.
    """
    query = args.get("query", "").strip()
    if not query:
        return {"ok": False, "error": "query is required"}
    user_id = args.get("user_id") or "default"
    limit = int(args.get("limit") or 5)
    ltm = getattr(engine, "long_term_memory", None)
    lineage_cache: Dict[str, Dict[str, Any]] = {}

    seen_ids: set = set()
    concepts: List[Dict[str, Any]] = []

    def _lineage_for(cid: str) -> Dict[str, Any]:
        cached = lineage_cache.get(cid)
        if cached is not None:
            return cached
        lineage: Dict[str, Any] = {}
        if ltm is not None and hasattr(ltm, "get_lineage"):
            try:
                lineage = ltm.get_lineage(cid) or {}
            except Exception:
                lineage = {}
        lineage_cache[cid] = lineage
        return lineage

    def _add(c) -> None:
        cid = getattr(c, "id", "")
        if not cid:
            return
        lineage_payload = _lineage_for(cid)
        current_id = lineage_payload.get("current_id") or cid
        if current_id != cid and ltm is not None:
            try:
                current = ltm.get_concept(current_id)
            except Exception:
                current = None
            if current is None:
                return
            c = current
            cid = current_id
            lineage_payload = _lineage_for(cid)
        if cid in seen_ids or lineage_payload.get("current_id", cid) != cid:
            return
        state = getattr(c, "state", "")
        state_value = state.value if hasattr(state, "value") else str(state)
        if state_value in {"archived", "suppressed"}:
            return
        if not getattr(c, "is_current_version", True):
            return
        # Filter SelfModel/system internals — these are about the agent itself,
        # not the user's facts, and they shouldn't pollute user-facing retrieval.
        tags = getattr(c, "context_tags", None)
        if isinstance(tags, dict) and tags.get("_internal"):
            return
        tags = tags if isinstance(tags, dict) else {}
        version_root = (
            getattr(c, "version_root", None)
            or tags.get("version_root")
            or cid
        )
        version_parent = getattr(c, "version_parent", None) or tags.get("version_parent")
        conflict_count = int(lineage_payload.get("conflict_count", 0) or 0)
        version_count = int(lineage_payload.get("version_count", 0) or 0)
        seen_ids.add(cid)
        concepts.append({
            "id": cid,
            "description": getattr(c, "description", "") or "",
            "type": str(getattr(c, "type", "")),
            "confidence": float(getattr(c, "confidence", 1.0) or 1.0),
            "created_at": (
                c.created_at.isoformat()
                if getattr(c, "created_at", None) else None
            ),
            "lineage": {
                "version_root": version_root,
                "version_parent": version_parent,
                "is_current_version": bool(getattr(c, "is_current_version", True)),
                "valid_from": _iso_or_none(getattr(c, "valid_from", None)),
                "valid_to": _iso_or_none(getattr(c, "valid_to", None)),
                "current_id": cid,
                "version_count": max(version_count, 1),
                "conflict_count": max(conflict_count, 0),
            },
            "provenance": {
                "source": tags.get("source"),
                "session_id": tags.get("session_id"),
                "person": tags.get("person"),
                "task": tags.get("task"),
                "event_key": tags.get("event_key"),
                "superseded_by": tags.get("superseded_by"),
                "superseded_at": tags.get("superseded_at"),
            },
        })

    memory_context: str = ""
    retrieval_stats: Dict[str, Any] = {}

    # 1) Canonical fused context + stats from engine retrieval.
    try:
        memory_context, retrieval_stats = engine._retrieve_hme(query)
    except Exception:
        memory_context = ""
        retrieval_stats = {}

    # 2) Structured memories from the same hybrid channels.
    context_tags = {
        "session_id": getattr(engine, "session_id", None),
        "person": None,
    }
    channel_limit = max(limit * 2, 8)
    cached_candidates = getattr(engine, "_last_hybrid_candidates", None)
    cached_query = getattr(engine, "_last_hybrid_query", None)
    hybrid_candidates = (
        list(cached_candidates)
        if isinstance(cached_candidates, list) and cached_query == query
        else []
    )
    sa = getattr(engine, "_spreading_activation", None)

    if not hybrid_candidates:
        try:
            graph_concepts = []
            if sa is not None:
                graph_concepts, _sa_stats = sa.retrieve(query, context_tags=context_tags)

            semantic_concepts = (
                engine._semantic_channel_candidates(
                    query=query,
                    query_embedding=None,
                    limit=channel_limit,
                )
                if hasattr(engine, "_semantic_channel_candidates")
                else []
            )
            lexical_concepts = (
                engine._lexical_channel_candidates(query=query, limit=channel_limit)
                if hasattr(engine, "_lexical_channel_candidates")
                else []
            )
            exact_concepts = (
                engine._exact_channel_candidates(query=query, limit=channel_limit)
                if hasattr(engine, "_exact_channel_candidates")
                else []
            )

            if hasattr(engine, "_fuse_hybrid_channels"):
                hybrid_candidates, _scores, _votes = engine._fuse_hybrid_channels(
                    channels={
                        "graph": graph_concepts,
                        "semantic": semantic_concepts,
                        "lexical": lexical_concepts,
                        "exact": exact_concepts,
                    },
                    context_tags=context_tags,
                    exact_match_ids={c.id for c in exact_concepts},
                )
            else:
                # Backward-compat fallback for older engines.
                hybrid_candidates = [
                    *graph_concepts,
                    *semantic_concepts,
                    *lexical_concepts,
                    *exact_concepts,
                ]
        except Exception:
            hybrid_candidates = []

    for c in hybrid_candidates[: limit * 3]:
        _add(c)

    # 3) Last fallback: text search if everything above returned nothing.
    if not concepts and ltm is not None:
        try:
            results = ltm.search_by_text(query, limit=limit)
            for c in results:
                _add(c)
        except Exception:
            pass

    retrieval_stats = retrieval_stats if isinstance(retrieval_stats, dict) else {}
    retrieval = {
        "query": query,
        "retrieved_count": len(concepts),
        "confidence": retrieval_stats.get("hypothesis_confidence", "none"),
        "decision": retrieval_stats.get("confidence_decision", "answer"),
        "fusion_mode": retrieval_stats.get("fusion_mode", "weighted_rrf"),
        "channel_count": int(retrieval_stats.get("channel_count", 0) or 0),
        "top_channel_agreement": int(retrieval_stats.get("top_channel_agreement", 0) or 0),
        "channels": {
            "graph": int(retrieval_stats.get("ltm_graph", 0) or 0),
            "semantic": int(retrieval_stats.get("ltm_semantic", 0) or 0),
            "lexical": int(retrieval_stats.get("ltm_lexical", 0) or 0),
            "exact": int(retrieval_stats.get("ltm_exact", 0) or 0),
        },
        "semantic_rerank": retrieval_stats.get("semantic_rerank") or {},
        "citations": [
            {
                "memory_id": m.get("id"),
                "version_root": (m.get("lineage") or {}).get("version_root"),
                "is_current_version": bool((m.get("lineage") or {}).get("is_current_version", True)),
                "source": (m.get("provenance") or {}).get("source"),
            }
            for m in concepts[:limit]
        ],
    }

    return {
        "ok": True,
        "user_id": user_id,
        "query": query,
        "memories": concepts[:limit],
        "memory_context": memory_context or "",
        "retrieval_stats": retrieval_stats,
        "retrieval": retrieval,
        "retrieved_count": len(concepts),
    }


def _consolidate_handler(args: Dict[str, Any], engine: Any) -> Dict[str, Any]:
    """Force a sleep cycle (consolidation + schema extraction + curiosity)."""
    user_id = args.get("user_id") or "default"
    mode = args.get("mode") or "deep"
    if mode not in ("deep", "micro"):
        return {"ok": False, "error": f"unknown mode: {mode}"}
    try:
        stats = engine.force_sleep(mode) or {}
    except Exception as e:
        return {"ok": False, "error": str(e)}
    # Coerce to JSON-serialisable shape.
    return {
        "ok": True,
        "user_id": user_id,
        "mode": mode,
        "schemas_formed": int(stats.get("schemas_formed", 0)),
        "concepts_consolidated": int(stats.get("concepts_consolidated", stats.get("consolidated", 0))),
        "concepts_forgotten": int(stats.get("concepts_forgotten", stats.get("forgotten", 0))),
        "contradictions_resolved": int(stats.get("contradictions_resolved", 0)),
    }


def _wake_summary_handler(args: Dict[str, Any], engine: Any) -> Dict[str, Any]:
    """Return what the agent learned during recent idle time."""
    user_id = args.get("user_id") or "default"
    since_hours = float(args.get("since_hours") or 24.0)
    since = datetime.now(timezone.utc) - timedelta(hours=since_hours)

    builder = getattr(engine, "_wake_summary_builder", None)
    if builder is None:
        try:
            from src.lifecycle.wake_summary import WakeSummaryBuilder
            builder = WakeSummaryBuilder(engine=engine)
        except Exception as e:
            return {"ok": False, "error": str(e)}

    try:
        summary = builder.build(since=since)
    except Exception as e:
        return {"ok": False, "error": str(e)}

    insights = getattr(summary, "insights", []) or []

    def serialize_insight(insight: Any) -> Dict[str, Any]:
        if isinstance(insight, dict):
            return dict(insight)
        return {
            "type": str(getattr(insight, "insight_type", "general")),
            "text": str(getattr(insight, "text", insight)),
            "entities": list(getattr(insight, "entities", []) or []),
            "confidence": float(getattr(insight, "confidence", 0.0) or 0.0),
            "occurrence_count": int(getattr(insight, "occurrence_count", 0) or 0),
            "source_sessions": list(getattr(insight, "source_sessions", []) or []),
        }

    return {
        "ok": True,
        "user_id": user_id,
        "since": since.isoformat(),
        "narrative": getattr(summary, "narrative", "") or "",
        "insights": [serialize_insight(insight) for insight in insights[:20]],
        "schemas_formed": getattr(summary, "schemas_formed_count", len(insights)),
    }


def _forget_handler(args: Dict[str, Any], engine: Any) -> Dict[str, Any]:
    """Remove a specific memory by ID. Privacy / correction primitive."""
    memory_id = args.get("memory_id", "").strip()
    if not memory_id:
        return {"ok": False, "error": "memory_id is required"}
    user_id = args.get("user_id") or "default"

    ltm = getattr(engine, "long_term_memory", None)
    if ltm is None:
        return {"ok": False, "error": "long_term_memory unavailable"}

    try:
        removed = ltm.remove_concept(memory_id)
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": bool(removed), "user_id": user_id, "memory_id": memory_id}


# ─── Schemas ──────────────────────────────────────────────────────────────


_USER_ID_FIELD = {
    "type": "string",
    "minLength": 1,
    "maxLength": 256,
    "description": "Stable identifier for the end-user whose memory this is. Defaults to 'default' for single-user deployments. Use a per-user value (email, account ID) for multi-user systems.",
    "default": "default",
}


TOOLS: List[ToolDef] = [
    ToolDef(
        name="add_memory",
        description=(
            "Store a fact, observation, or event in long-term memory. "
            "Call this when the user says something worth remembering for "
            "future conversations: a preference, a fact about themselves, a "
            "recent event, a recurring routine. Returns a memory_id you can "
            "use later with the forget tool."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 65536,
                    "description": "The fact or observation to remember, in natural language. Example: 'User prefers vegan food and lives in Seattle.'",
                },
                "user_id": _USER_ID_FIELD,
                "replaces_prior": {
                    "type": "boolean",
                    "description": (
                        "Set TRUE only when the user EXPLICITLY corrects a prior "
                        "fact they themselves stated ('I'm Saish, not Alex' / "
                        "'actually I moved to Seattle'). Flips on contradiction "
                        "versioning so the prior same-type, semantically-similar "
                        "fact gets superseded. Leave FALSE (default) for new "
                        "facts, additive details, or when a different person "
                        "joins the conversation. An aggressive default here "
                        "would wipe the user's stored data."
                    ),
                    "default": False,
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional structured tags (e.g., {'topic': 'food', 'source': 'profile_setup'}).",
                    "additionalProperties": True,
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        handler=_add_memory_handler,
        examples=[
            {"text": "User's name is Saish and they live in Bangalore."},
            {"text": "I prefer dark mode and decline meeting requests before 10am.", "user_id": "saish@example.com"},
            {"text": "My name is Saish.", "replaces_prior": True},
        ],
    ),
    ToolDef(
        name="search_memory",
        description=(
            "Retrieve memories relevant to a query. Uses associative "
            "spreading-activation retrieval (not just vector similarity), "
            "so question-form queries like 'what should I avoid for lunch?' "
            "can reach declarative facts like 'I have a peanut allergy' "
            "stored on a different day. Call this before responding to any "
            "message where prior context might matter."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 8192,
                    "description": "The question or topic to search for. Free text.",
                },
                "user_id": _USER_ID_FIELD,
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of memories to return.",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 50,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=_search_memory_handler,
        examples=[
            {"query": "What does the user do for work?"},
            {"query": "What food preferences did they mention?", "limit": 3},
        ],
    ),
    ToolDef(
        name="sleep",
        description=(
            "Trigger a sleep cycle to consolidate recent experiences into "
            "long-term patterns. The cycle runs schema extraction (REM-phase), "
            "contradiction resolution, adaptive forgetting, and curiosity-driven "
            "knowledge-gap filling. Most agents don't need to call this manually "
            "— SCM's idle-aware daemon fires it automatically when the session "
            "goes quiet. Call this only if you want to force consolidation "
            "before reading a wake-summary."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "user_id": _USER_ID_FIELD,
                "mode": {
                    "type": "string",
                    "enum": ["deep", "micro"],
                    "description": "deep = full NREM+REM consolidation (heavier); micro = lightweight replay (faster).",
                    "default": "deep",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        handler=_consolidate_handler,
    ),
    ToolDef(
        name="wake_summary",
        description=(
            "Return a structured report of what was learned during the most "
            "recent idle period — patterns the agent noticed, contradictions "
            "it resolved, knowledge gaps it filled. This is the 'while you "
            "were away' moment. Surface this to the user when they return "
            "from a long absence."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "user_id": _USER_ID_FIELD,
                "since_hours": {
                    "type": "number",
                    "description": "How far back to summarise. 24 = since yesterday morning. 168 = past week.",
                    "default": 24.0,
                    "minimum": 0.5,
                    "maximum": 8760.0,
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        handler=_wake_summary_handler,
    ),
    ToolDef(
        name="forget",
        description=(
            "Permanently remove a specific memory. Use when the user requests "
            "deletion ('forget what I said about X') or when correcting an "
            "incorrectly-stored fact. Note: SCM's contradiction-versioning "
            "machinery already handles updates automatically (when the user "
            "says X then later says ~X), so you usually want add_memory with "
            "the new value, not forget. Use forget only for genuine deletion."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "memory_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 512,
                    "description": "The id returned by a previous add_memory or search_memory call.",
                },
                "user_id": _USER_ID_FIELD,
            },
            "required": ["memory_id"],
            "additionalProperties": False,
        },
        handler=_forget_handler,
    ),
]


# ─── Format exporters ─────────────────────────────────────────────────────


def to_openai_tool(tool: ToolDef) -> Dict[str, Any]:
    """Render a ToolDef as an OpenAI function-calling tool spec.

    Compatible with: OpenAI chat-completions, OpenAI Assistants API,
    DeepSeek (OpenAI-compatible), Together AI, Anyscale, Voyage's
    function-calling endpoints, and anything that accepts the OpenAI
    'tools' array format.
    """
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,
        },
    }


def to_anthropic_tool(tool: ToolDef) -> Dict[str, Any]:
    """Render a ToolDef as an Anthropic Claude tool spec."""
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    }


def to_gemini_function(tool: ToolDef) -> Dict[str, Any]:
    """Render a ToolDef as a Google Gemini FunctionDeclaration."""
    return {
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.input_schema,
    }


def to_openapi_path(tool: ToolDef, base_path: str = "/v1") -> Dict[str, Any]:
    """Render a ToolDef as an OpenAPI 3.1 path object.

    Used for ChatGPT Custom GPT 'Actions' which require an OpenAPI spec.
    """
    routes = {
        "add_memory": ("post", f"{base_path}/memories"),
        "search_memory": ("post", f"{base_path}/memories/search"),
        "sleep": ("post", f"{base_path}/memories/sleep"),
        "wake_summary": ("get", f"{base_path}/wake-summary"),
        "forget": ("delete", f"{base_path}/memories/{{memory_id}}"),
    }
    method, path = routes[tool.name]
    operation: Dict[str, Any] = {
        "operationId": tool.name,
        "summary": tool.description,
        "responses": {
            "200": {
                "description": f"{tool.name} response",
                "content": {
                    "application/json": {"schema": {"type": "object"}},
                },
            },
        },
    }
    if method == "post":
        operation["requestBody"] = {
            "required": True,
            "content": {
                "application/json": {"schema": tool.input_schema},
            },
        }
    elif tool.name == "wake_summary":
        operation["parameters"] = [
            {
                "name": name,
                "in": "query",
                "required": False,
                "schema": schema,
            }
            for name, schema in tool.input_schema["properties"].items()
        ]
    else:
        properties = tool.input_schema["properties"]
        operation["parameters"] = [
            {
                "name": "memory_id",
                "in": "path",
                "required": True,
                "schema": properties["memory_id"],
            },
            {
                "name": "user_id",
                "in": "query",
                "required": False,
                "schema": properties["user_id"],
            },
        ]
    return {path: {method: operation}}


def export_all_openai() -> List[Dict[str, Any]]:
    return [to_openai_tool(t) for t in TOOLS]


def export_all_anthropic() -> List[Dict[str, Any]]:
    return [to_anthropic_tool(t) for t in TOOLS]


def export_all_gemini() -> List[Dict[str, Any]]:
    return [to_gemini_function(t) for t in TOOLS]


def export_openapi_spec(server_url: str = "https://api.scm.example.com") -> Dict[str, Any]:
    """Full OpenAPI 3.1 spec covering all five tools. Suitable for upload
    to a ChatGPT Custom GPT as the Actions schema."""
    paths: Dict[str, Any] = {}
    for tool in TOOLS:
        paths.update(to_openapi_path(tool))
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "SCM Memory API",
            "description": (
                "Memory layer that works like human memory — wake phase "
                "(attention, encoding, retrieval) plus sleep phase "
                "(consolidation, schema extraction, knowledge-gap filling)."
            ),
            "version": __version__,
        },
        "servers": [{"url": server_url}],
        "paths": paths,
    }


def get_tool(name: str) -> Optional[ToolDef]:
    """Look up a tool by name."""
    if name == "consolidate":
        name = "sleep"
    for t in TOOLS:
        if t.name == name:
            return t
    return None
