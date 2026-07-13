"""Provider-neutral embedded agent pattern.

Search before answering, persist meaningful user facts, and sleep between
sessions. No SCM server or SCM endpoint is involved.
"""

from scm import SCM


def answer_with_memory(memory: SCM, user_text: str) -> str:
    recalled = memory.search_memory(user_text, limit=3)
    facts = [item["description"] for item in recalled.get("memories", [])]
    if not user_text.strip().endswith("?"):
        memory.add_memory(user_text)
    return (
        "Relevant memory: " + "; ".join(facts[:2])
        if facts
        else "No relevant memory yet."
    )


def main() -> int:
    with SCM(user_id="agent-example") as memory:
        for turn in (
            "Project SCM is an embedded lifecycle-memory runtime.",
            "The product must work without API keys.",
            "What is the project?",
        ):
            print(f"user: {turn}")
            print(f"agent: {answer_with_memory(memory, turn)}")

        memory.sleep("deep")
        print("wake summary:")
        print(memory.wake_summary().get("narrative") or "(nothing to summarize yet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
