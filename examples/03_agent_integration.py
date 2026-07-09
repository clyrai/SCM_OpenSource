"""Minimal agent integration pattern.

SCM is not the LLM. It is the memory runtime beside the LLM. This example
shows the product pattern without requiring LangChain or a provider key:

1. Search memory before answering.
2. Generate the app/agent response however you like.
3. Add durable user facts back into SCM.
4. Let SCM sleep and produce a wake summary.

Expected output shape:

    user: Project SCM is a product-grade memory runtime.
    agent: ...
    wake summary:
    ...
"""

from scm import SCMEngine


def answer_with_memory(memory: SCMEngine, user_text: str) -> str:
    recalled = memory.search_memory(user_text, limit=3)
    facts = [m["description"] for m in recalled.get("memories", [])]

    if not user_text.strip().endswith("?"):
        memory.add_memory(user_text)

    if facts:
        return "I found relevant memory: " + "; ".join(facts[:2])
    return "I do not have relevant memory yet, but I stored this turn."


def main() -> int:
    memory = SCMEngine(session_id="agent-demo", sandbox=True, offline=True)

    turns = [
        "Project SCM is a product-grade memory runtime.",
        "The examples must work without API keys.",
        "What is the project?",
    ]

    for turn in turns:
        print(f"user: {turn}")
        print(f"agent: {answer_with_memory(memory, turn)}")

    memory.sleep("deep")
    wake = memory.wake_summary()
    print("wake summary:")
    print(wake.get("narrative") or "(nothing to summarize yet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
