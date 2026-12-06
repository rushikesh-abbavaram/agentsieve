"""Unit tests for the AgentSieve agent workflow."""

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentsieve.workflows import agent_graph


class ToolCapableFakeModel(FakeMessagesListChatModel):
    """Fake chat model that supports LangChain agent tool binding."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        """Accept tool definitions and return this deterministic fake model."""
        return self


def test_agent_graph_returns_model_response(monkeypatch):
    """The graph should return the model response when no tool is requested."""

    fake_model = ToolCapableFakeModel(
        responses=[
            AIMessage(content="Fake response to: Hello AgentSieve"),
        ]
    )

    monkeypatch.setattr(agent_graph, "get_model", lambda: fake_model)

    graph = agent_graph.build_agent_graph()

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="Hello AgentSieve"),
            ]
        }
    )

    messages = result["messages"]

    assert len(messages) == 2
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert messages[0].content == "Hello AgentSieve"
    assert messages[1].content == "Fake response to: Hello AgentSieve"


def test_agent_graph_preserves_full_message_history(monkeypatch):
    """The graph should preserve the existing conversation history."""

    fake_model = ToolCapableFakeModel(
        responses=[
            AIMessage(content="Recorded response"),
        ]
    )

    monkeypatch.setattr(agent_graph, "get_model", lambda: fake_model)

    graph = agent_graph.build_agent_graph()

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="First message"),
                HumanMessage(content="Latest message"),
            ]
        }
    )

    messages = result["messages"]

    assert len(messages) == 3
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], HumanMessage)
    assert isinstance(messages[2], AIMessage)

    assert messages[0].content == "First message"
    assert messages[1].content == "Latest message"
    assert messages[2].content == "Recorded response"


def test_agent_graph_executes_requested_tool(monkeypatch):
    """The agent should execute a requested tool and return its result."""

    fake_model = ToolCapableFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {"expression": "25 * 4"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The result is 100."),
        ]
    )

    monkeypatch.setattr(agent_graph, "get_model", lambda: fake_model)

    graph = agent_graph.build_agent_graph()

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="What is 25 * 4?"),
            ]
        }
    )

    messages = result["messages"]

    assert len(messages) == 4
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert isinstance(messages[2], ToolMessage)
    assert isinstance(messages[3], AIMessage)

    assert messages[2].content == "100.0"
    assert messages[3].content == "The result is 100."
