"""Prove an installed wheel runs LangChain middleware without an SCM server."""
from __future__ import annotations

import json
from typing import Any

from pydantic import Field
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from scm import SCM


class ProbeModel(BaseChatModel):
    seen: list[list[Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scm-installed-wheel-probe"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        rendered = "\n".join(str(message.content) for message in messages)
        if "Extract durable user-memory concepts" in rendered:
            content = json.dumps({
                "concepts": [{
                    "type": "preference",
                    "description": "Alice prefers concise answers",
                    "novelty": 0.8,
                    "emotional": 0.0,
                    "task_relevance": 0.8,
                }]
            }) if "concise" in rendered.lower() else '{"concepts":[]}'
        elif "Alice prefers concise answers" in rendered:
            content = "I will answer concisely."
        else:
            content = "Acknowledged."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def main() -> int:
    model = ProbeModel()
    with SCM(user_id="wheel-langchain", auto_sleep=False) as memory:
        agent = create_agent(model=model, tools=[], middleware=[memory.langchain()])
        agent.invoke({
            "messages": [{"role": "user", "content": "Alice prefers concise answers."}]
        })
        result = agent.invoke({
            "messages": [{"role": "user", "content": "How should you answer me?"}]
        })
        assert result["messages"][-1].content == "I will answer concisely."
        assert memory.search_memory("communication preference")["retrieved_count"] >= 1
    print(json.dumps({"ok": True, "surface": "embedded-langchain"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
