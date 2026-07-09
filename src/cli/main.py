"""
SCM command-line interface.

Sub-commands:
    scm chat                Interactive REPL with the agent.
    scm sleep               Force a deep-sleep cycle.
    scm wake-summary        Show what the agent learned during the most recent idle.
    scm status              Show memory stats (concept counts, schemas, gaps).
    scm export <path>       Dump memory state to JSON.
    scm import <path>       Load memory state from JSON.
    scm serve               Run the FastAPI service (delegates to uvicorn).
    scm demo                Run the 60-second local lifecycle-memory demo.
    scm doctor              Check package, assets, data dir, and provider config.
    scm version             Print the SCM version.
    scm config              Print resolved configuration.

Profiles are env-driven (see docs/DEPLOYMENT.md). The CLI honours:
    LLM_PROVIDER          ollama | deepseek | openai | empty (default: offline)
    SCM_EMBEDDING_BACKEND sentence_transformers | ollama | openai_compat | hash
    SCM_DATA_DIR          where to persist sessions (default: ~/.scm)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional


# ---------- shared helpers -----------------------------------------------


def _scm_data_dir() -> Path:
    p = Path(os.environ.get("SCM_DATA_DIR", str(Path.home() / ".scm")))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _build_engine(session_id: Optional[str] = None, profile: str = "chatbot"):
    """Construct a ChatEngine using env-configured LLM + embedding backends."""
    # Lazy import — keeps `scm version` and `scm --help` fast.
    from src.chat.engine import ChatEngine
    from src.chat import engine as engine_mod
    from src.core.encoder import MeaningEncoder
    from src.lifecycle.curiosity import (
        CuriosityConfig,
        CuriosityEngine,
        StaticDictionarySource,
    )
    from src.lifecycle.wake_summary import WakeSummaryBuilder
    from src.sleep.deep_sleep import DeepSleep
    from src.sleep.schema_extractor import SchemaExtractor, SchemaExtractorConfig
    from src.sleep.sleep_cycle import SleepCycleOrchestrator

    engine_mod.HME_ENABLED = True

    # LLM extractor: heuristic if no provider configured.
    from src.llm import OfflineLLM

    llm = OfflineLLM()
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    if provider in ("ollama", "deepseek", "openai"):
        try:
            from src.llm import LLMExtractor
            llm = LLMExtractor(provider=provider)
        except Exception as e:
            print(f"[scm] LLM extractor unavailable ({e}); using offline heuristic.")

    # Embedding backend: respects env SCM_EMBEDDING_BACKEND.
    encoder = MeaningEncoder(llm=None if getattr(llm, "provider", None) == "offline" else llm)

    deep = DeepSleep(
        enable_synthesis=False,
        enable_schema_extraction=True,
        schema_extractor=SchemaExtractor(
            config=SchemaExtractorConfig(enabled=True),
        ),
        enable_paraphrase=True,
        enable_curiosity=True,
        curiosity_engine=CuriosityEngine(
            sources=[StaticDictionarySource({})],  # extend via SCM_CURIOSITY_DICT
            config=CuriosityConfig(enabled=True, min_occurrences=2, max_gaps_per_cycle=3),
        ),
    )
    orch = SleepCycleOrchestrator(deep_sleep=deep)

    sid = session_id or os.environ.get("SCM_SESSION_ID") or "cli"
    engine = ChatEngine(
        llm=llm,
        encoder=encoder,
        sleep_orchestrator=orch,
        session_id=sid,
        profile=profile,
        sandbox_mode=False,
        enable_persistence=True,
        enable_auto_sleep=False,
    )
    # Attach a WakeSummaryBuilder so the wake-summary command works.
    engine._wake_summary_builder = WakeSummaryBuilder(engine=engine)  # type: ignore[attr-defined]
    return engine


def _format_concept_counts(stats: dict) -> str:
    lt = stats.get("long_term_memory", stats)
    return (
        f"  concepts active     : {lt.get('active_count', '?')}\n"
        f"  concepts archived   : {lt.get('archived_count', '?')}\n"
        f"  concepts suppressed : {lt.get('suppressed_count', '?')}\n"
        f"  relations           : {lt.get('relation_count', '?')}\n"
    )


# ---------- subcommands ---------------------------------------------------


def cmd_chat(args: argparse.Namespace) -> int:
    """Interactive REPL: type a message, get a response, watch memory grow."""
    print("SCM interactive session. Type /help for commands, /quit to exit.")
    print(f"Data dir: {_scm_data_dir()} | session: {args.session}")
    engine = _build_engine(session_id=args.session)

    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, *rest = line[1:].split(maxsplit=1)
            arg = rest[0] if rest else ""
            if cmd in {"quit", "q", "exit"}:
                break
            elif cmd == "help":
                print(textwrap.dedent("""\
                    /quit            exit
                    /sleep           force a deep-sleep consolidation cycle
                    /wake [HOURS]    show wake-summary for the last N hours (default 24)
                    /status          memory stats
                    /export PATH     write memory state to JSON
                    /clear           reset all memory (dangerous)
                """))
            elif cmd == "sleep":
                print("(running deep sleep…)")
                stats = engine.force_sleep("deep") or {}
                schemas = stats.get("schemas_formed", 0)
                print(f"done. schemas formed: {schemas}")
            elif cmd == "wake":
                hours = float(arg) if arg.strip() else 24.0
                since = datetime.utcnow() - timedelta(hours=hours)
                ws = engine._wake_summary_builder.build(since=since)  # type: ignore[attr-defined]
                _print_wake_summary(ws)
            elif cmd == "status":
                print(_format_concept_counts(engine.get_memory_report()))
            elif cmd == "export":
                if not arg.strip():
                    print("usage: /export PATH")
                    continue
                path = Path(arg.strip())
                with path.open("w") as f:
                    json.dump(engine.export_memory(), f, indent=2, default=str)
                print(f"wrote {path}")
            elif cmd == "clear":
                engine.reset_memory()
                print("(memory reset)")
            else:
                print(f"unknown command: /{cmd}")
            continue

        response, meta = engine.chat(line)
        if response:
            print(f"agent> {response}")
        if args.show_meta:
            print(f"  [retrieved={meta.get('memories_retrieved', 0)}, "
                  f"new_concepts={meta.get('concepts_added', 0)}]")
    return 0


def cmd_sleep(args: argparse.Namespace) -> int:
    """Force a sleep cycle and report what changed."""
    engine = _build_engine(session_id=args.session)
    print(f"forcing {args.mode}-sleep cycle…")
    stats = engine.force_sleep(args.mode) or {}
    print(json.dumps(stats, indent=2, default=str))
    return 0


def cmd_wake_summary(args: argparse.Namespace) -> int:
    """Print the wake-summary for the last N hours."""
    engine = _build_engine(session_id=args.session)
    since = datetime.utcnow() - timedelta(hours=args.hours)
    ws = engine._wake_summary_builder.build(since=since)  # type: ignore[attr-defined]
    _print_wake_summary(ws, as_json=args.json)
    return 0


def _print_wake_summary(ws, as_json: bool = False) -> None:
    """Pretty-print or JSON-dump a WakeSummary object."""
    if as_json:
        payload = {
            "narrative": getattr(ws, "narrative", ""),
            "insights": [str(i) for i in getattr(ws, "insights", []) or []],
            "schemas": [str(s) for s in getattr(ws, "schemas", []) or []],
            "gaps_filled": [str(g) for g in getattr(ws, "gaps_filled", []) or []],
        }
        print(json.dumps(payload, indent=2))
        return

    narrative = getattr(ws, "narrative", "") or "(no narrative produced)"
    print()
    print("─" * 60)
    print(narrative)
    print("─" * 60)
    insights = getattr(ws, "insights", []) or []
    if insights:
        print(f"\ninsights ({len(insights)}):")
        for i in insights[:8]:
            print(f"  • {i}")
    print()


def cmd_status(args: argparse.Namespace) -> int:
    """Show memory stats."""
    engine = _build_engine(session_id=args.session)
    report = engine.get_memory_report()
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(f"Session: {args.session}")
        print(_format_concept_counts(report))
        wm = report.get("working_memory", {})
        if wm:
            print(f"  WM episodes         : {wm.get('episode_count', '?')}")
        sleep = report.get("sleep_cycles", {})
        if sleep:
            print(f"  sleep cycles run    : {sleep.get('total_cycles', 0)}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    engine = _build_engine(session_id=args.session)
    data = engine.export_memory()
    path = Path(args.path)
    with path.open("w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    engine = _build_engine(session_id=args.session)
    path = Path(args.path)
    with path.open() as f:
        data = json.load(f)
    engine.import_memory(data)
    print(f"loaded {path}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the FastAPI service (delegates to uvicorn)."""
    try:
        import uvicorn
    except ImportError:
        print("error: uvicorn not installed. run: pip install uvicorn", file=sys.stderr)
        return 1
    print(f"starting SCM server on {args.host}:{args.port}…")
    uvicorn.run(
        "src.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def _demo_uses_default_runtime() -> bool:
    """True when no provider was configured before `scm demo` started."""
    return not os.environ.get("LLM_PROVIDER") and not os.environ.get("SCM_EMBEDDING_BACKEND")


def _apply_demo_defaults() -> str:
    """Make `scm demo` work offline unless the user already configured providers."""
    if _demo_uses_default_runtime():
        os.environ.setdefault("LLM_PROVIDER", "")
        os.environ.setdefault("SCM_EMBEDDING_BACKEND", "hash")
        os.environ.setdefault("IDLE_LEARNER_ENABLED", "false")
        return "offline/hash"
    provider = os.environ.get("LLM_PROVIDER") or "offline"
    embedding = os.environ.get("SCM_EMBEDDING_BACKEND") or "default"
    return f"{provider}/{embedding}"


def _version_string() -> str:
    try:
        import importlib.metadata as md
        return md.version("scm-memory")
    except Exception:
        try:
            import tomllib
            here = Path(__file__).resolve().parents[2]
            data = tomllib.loads((here / "pyproject.toml").read_text())
            return str(data["project"]["version"])
        except Exception:
            return "(unknown)"


def _redacted_env_value(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        return "(unset)"
    if "KEY" in name or "TOKEN" in name or "SECRET" in name:
        return "[set, redacted]"
    return value


def _print_demo_banner(url: str, mode: str) -> None:
    print("SCM local demo")
    print(f"  url      : {url}")
    print(f"  data_dir : {_scm_data_dir()}")
    print(f"  mode     : {mode}")
    print()
    print("Try this in the browser:")
    print("  1. Add three facts about yourself or a project.")
    print("  2. Click /sleep to force consolidation.")
    print("  3. Read the wake summary and search memory.")
    print()
    print("SCM is running as lifecycle memory: add, search, sleep, wake_summary, forget.")


def cmd_demo(args: argparse.Namespace) -> int:
    """Run the 60-second local product demo."""
    mode = _apply_demo_defaults()
    url = f"http://{args.host}:{args.port}/demo"
    _print_demo_banner(url, mode)
    if args.dry_run:
        print()
        print("dry_run: server not started")
        return 0
    if args.open:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass
    try:
        import uvicorn
    except ImportError:
        print("error: uvicorn not installed. run: pip install scm-memory", file=sys.stderr)
        return 1
    print()
    print("starting SCM demo server...")
    uvicorn.run(
        "src.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def _doctor_check(name: str, fn) -> tuple[bool, str]:
    try:
        return True, str(fn())
    except Exception as exc:
        return False, str(exc)


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check whether this SCM install is ready for local product use."""
    checks: list[tuple[str, bool, str]] = []

    checks.append(("package_version", True, _version_string()))

    def check_data_dir() -> str:
        data_dir = _scm_data_dir()
        probe = data_dir / ".scm-doctor-write-test"
        probe.write_text("ok")
        probe.unlink(missing_ok=True)
        return str(data_dir)

    checks.append(("data_dir_writable", *_doctor_check("data_dir_writable", check_data_dir)))

    def check_assets() -> str:
        import importlib.resources as resources

        required = [
            resources.files("src.core").joinpath("locales/en.json"),
            resources.files("src.api").joinpath("static/demo.html"),
            resources.files("src.api").joinpath("static/app.html"),
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise RuntimeError("missing package assets: " + ", ".join(missing))
        return "runtime JSON and static assets present"

    checks.append(("package_assets", *_doctor_check("package_assets", check_assets)))

    def check_sdk() -> str:
        from scm import SCMClient, SCMEngine

        assert SCMEngine is not None
        assert SCMClient is not None
        return "SCMEngine and SCMClient importable"

    checks.append(("python_sdk", *_doctor_check("python_sdk", check_sdk)))

    def check_rest_app() -> str:
        from src.api.main import app

        assert app is not None
        return "FastAPI app importable"

    checks.append(("rest_api", *_doctor_check("rest_api", check_rest_app)))

    env = {
        "LLM_PROVIDER": _redacted_env_value("LLM_PROVIDER"),
        "OPENAI_API_KEY": _redacted_env_value("OPENAI_API_KEY"),
        "DEEPSEEK_API_KEY": _redacted_env_value("DEEPSEEK_API_KEY"),
        "SCM_EMBEDDING_BACKEND": _redacted_env_value("SCM_EMBEDDING_BACKEND"),
        "SCM_DATA_DIR": _redacted_env_value("SCM_DATA_DIR"),
    }
    ok = all(item[1] for item in checks)
    if args.json:
        print(json.dumps({
            "ok": ok,
            "checks": [
                {"name": name, "ok": passed, "detail": detail}
                for name, passed, detail in checks
            ],
            "environment": env,
        }, indent=2))
        return 0 if ok else 1

    print("SCM doctor")
    for name, passed, detail in checks:
        mark = "ok" if passed else "fail"
        print(f"  {mark:4} {name}: {detail}")
    print("  env  provider config:")
    for key, value in env.items():
        print(f"       {key}: {value}")
    if ok:
        print()
        print("SCM is ready for local plug-and-play use.")
    return 0 if ok else 1


def cmd_mcp(args: argparse.Namespace) -> int:
    """Run the SCM MCP server (stdio by default; for Claude Desktop / Cursor / any MCP client)."""
    if args.transport == "http":
        os.environ["SCM_MCP_TRANSPORT"] = "http"
        if args.host:
            os.environ["SCM_MCP_HOST"] = args.host
        if args.port:
            os.environ["SCM_MCP_PORT"] = str(args.port)
    if args.idle_seconds is not None:
        os.environ["SCM_IDLE_THRESHOLD_SEC"] = str(args.idle_seconds)
    if args.no_auto_sleep:
        os.environ["SCM_AUTO_SLEEP_DISABLE"] = "1"
    from src.integrations.mcp_server import main as mcp_main
    return mcp_main()


def cmd_version(args: argparse.Namespace) -> int:
    print(_version_string())
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    """Print resolved configuration."""
    keys = [
        "LLM_PROVIDER", "LLM_MODEL", "DEEPSEEK_MODEL", "OPENAI_MODEL",
        "SCM_EMBEDDING_BACKEND", "SCM_EMBEDDING_MODEL", "EMBEDDING_DIM",
        "OLLAMA_BASE_URL", "SCM_DATA_DIR", "SCM_SESSION_ID",
    ]
    print(f"data_dir: {_scm_data_dir()}")
    for k in keys:
        v = os.environ.get(k)
        print(f"  {k}: {v or '(unset)'}")
    return 0


# ---------- argparse plumbing --------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scm",
        description="SCM — memory that works like yours. Wake + sleep phases for AI agents.",
    )
    parser.add_argument("--session", default=os.environ.get("SCM_SESSION_ID", "default"),
                        help="session identifier (default: 'default')")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chat = sub.add_parser("chat", help="interactive REPL")
    p_chat.add_argument("--show-meta", action="store_true", help="print retrieval metadata per turn")
    p_chat.set_defaults(func=cmd_chat)

    p_sleep = sub.add_parser("sleep", help="force a sleep cycle")
    p_sleep.add_argument("--mode", choices=["deep", "micro"], default="deep")
    p_sleep.set_defaults(func=cmd_sleep)

    p_wake = sub.add_parser("wake-summary", help="show what was learned recently")
    p_wake.add_argument("--hours", type=float, default=24.0)
    p_wake.add_argument("--json", action="store_true")
    p_wake.set_defaults(func=cmd_wake_summary)

    p_status = sub.add_parser("status", help="memory stats")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_export = sub.add_parser("export", help="dump memory state to JSON")
    p_export.add_argument("path")
    p_export.set_defaults(func=cmd_export)

    p_import = sub.add_parser("import", help="load memory state from JSON")
    p_import.add_argument("path")
    p_import.set_defaults(func=cmd_import)

    p_serve = sub.add_parser("serve", help="run the FastAPI service")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    p_demo = sub.add_parser(
        "demo",
        help="run the 60-second local lifecycle-memory demo",
        description=(
            "Start SCM's local product demo. Defaults to offline/hash mode "
            "unless LLM_PROVIDER or SCM_EMBEDDING_BACKEND is already set."
        ),
    )
    p_demo.add_argument("--host", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=8000)
    p_demo.add_argument("--reload", action="store_true")
    p_demo.add_argument("--open", action="store_true", help="open the demo URL in a browser")
    p_demo.add_argument("--dry-run", action="store_true", help="print resolved demo config without starting the server")
    p_demo.set_defaults(func=cmd_demo)

    p_doctor = sub.add_parser("doctor", help="check SCM install health")
    p_doctor.add_argument("--json", action="store_true")
    p_doctor.set_defaults(func=cmd_doctor)

    p_mcp = sub.add_parser(
        "mcp",
        help="run the MCP server (Claude Desktop, Cursor, ChatGPT-with-MCP, any MCP client)",
        description=(
            "Start the SCM MCP server, exposing five tools (add_memory, "
            "search_memory, sleep, wake_summary, forget) to any "
            "MCP-compatible client. Sleep is auto-fired when a user has "
            "been idle past the threshold (default 300s)."
        ),
    )
    p_mcp.add_argument("--transport", choices=["stdio", "http"], default="stdio",
                       help="stdio for Claude Desktop / Cursor; http for everything else")
    p_mcp.add_argument("--host", default=None, help="HTTP host (only with --transport http)")
    p_mcp.add_argument("--port", type=int, default=None, help="HTTP port (only with --transport http)")
    p_mcp.add_argument("--idle-seconds", type=float, default=None,
                       help="auto-sleep idle threshold in seconds (default 300)")
    p_mcp.add_argument("--no-auto-sleep", action="store_true",
                       help="disable autonomous sleep cycles (manual sleep only)")
    p_mcp.set_defaults(func=cmd_mcp)

    p_version = sub.add_parser("version", help="print version")
    p_version.set_defaults(func=cmd_version)

    p_config = sub.add_parser("config", help="print resolved configuration")
    p_config.set_defaults(func=cmd_config)

    return parser


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
