"""Offline SCM quickstart.

Run:
    python examples/01_quickstart.py

This example uses only the public Python SDK. It does not require an API key,
Ollama, a server, or network access.
"""

from scm import SCMEngine


def main() -> int:
    memory = SCMEngine(session_id="quickstart", sandbox=True, offline=True)

    print("adding memories")
    memory.add_memory("My name is Saish.")
    memory.add_memory("I am a backend engineer working on distributed systems.")
    memory.add_memory("Every Sunday I walk by the lake.")

    print("running sleep")
    sleep = memory.sleep("deep")
    print(f"sleep ok: {sleep.get('ok')} schemas={sleep.get('schemas_formed', 0)}")

    print("searching memory")
    result = memory.search_memory("what does the user do for work?", limit=3)
    for item in result.get("memories", []):
        print(f"- {item['description']}")

    summary = memory.wake_summary()
    print("wake summary:")
    print(summary.get("narrative") or "(nothing to summarize yet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
