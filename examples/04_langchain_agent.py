"""Attach embedded SCM to any LangChain 1.x chat model.

Pass your existing LangChain model to ``build_agent``. SCM itself requires no
additional provider credential, server, or endpoint.
"""

from langchain.agents import create_agent

from scm import SCM


def build_agent(model, tools=()):
    memory = SCM(user_id="alice")
    agent = create_agent(
        model=model,
        tools=list(tools),
        middleware=[memory.langchain()],
    )
    return agent, memory


def run(model) -> str:
    agent, memory = build_agent(model)
    try:
        result = agent.invoke({
            "messages": [{"role": "user", "content": "I prefer concise answers."}]
        })
        return str(result["messages"][-1].content)
    finally:
        memory.close()
