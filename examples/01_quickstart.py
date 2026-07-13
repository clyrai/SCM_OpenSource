"""Offline embedded SCM quickstart.

Run:
    python examples/01_quickstart.py

No API key, SCM server, account, or network access is required.
"""

from scm import SCM


def main() -> int:
    with SCM(user_id="quickstart") as memory:
        print("adding memories")
        memory.add_memory("My name is Saish.")
        memory.add_memory("I am a backend engineer working on distributed systems.")
        memory.add_memory("Every Sunday I walk by the lake.")

        print("running sleep")
        sleep = memory.sleep("deep")
        print(f"schemas formed: {sleep.get('schemas_formed', 0)}")

        print("searching memory")
        result = memory.search_memory("what does the user do for work?", limit=3)
        for item in result.get("memories", []):
            print(f"- {item['description']}")

        print("wake summary:")
        summary = memory.wake_summary()
        print(summary.get("narrative") or "(nothing to summarize yet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
