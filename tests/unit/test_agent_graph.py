"""Unit tests for the AgentSieve agent workflow."""

from unittest.mock import Mock

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentsieve.retrieval.retriever import RetrievedDocument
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


def test_routes_to_agent_by_default():
    """The graph should select the general agent by default."""

    assert agent_graph.route_mode({"messages": []}) == "agent"


def test_routes_to_agent_explicitly():
    """The graph should select the general agent when requested."""

    assert (
        agent_graph.route_mode(
            {
                "messages": [],
                "mode": agent_graph.ExecutionMode.AGENT,
            }
        )
        == "agent"
    )


def test_routes_to_rag_explicitly():
    """The graph should select RAG when requested."""

    assert (
        agent_graph.route_mode(
            {
                "messages": [],
                "mode": agent_graph.ExecutionMode.RAG,
            }
        )
        == "rag"
    )


def test_rejects_unsupported_execution_mode():
    """The router should reject unsupported execution modes."""

    with pytest.raises(ValueError, match="Unsupported execution mode"):
        agent_graph.route_mode(
            {
                "messages": [],
                "mode": "unknown",
            }
        )


def test_rejects_rag_mode_without_pipeline(monkeypatch):
    """The graph should reject RAG execution without a configured pipeline."""

    monkeypatch.setattr(
        agent_graph,
        "build_general_agent",
        lambda model=None: Mock(),
    )

    graph = agent_graph.build_agent_graph()

    with pytest.raises(ValueError, match="RAG mode requires a configured RAGPipeline"):
        graph.invoke(
            {
                "messages": [],
                "mode": agent_graph.ExecutionMode.RAG,
            }
        )


def test_agent_graph_executes_rag_pipeline(monkeypatch):
    """The graph should execute RAG and return its answer and sources."""

    fake_model = ToolCapableFakeModel(
        responses=[
            AIMessage(content="This model should not be invoked."),
        ]
    )

    monkeypatch.setattr(agent_graph, "get_model", lambda: fake_model)

    source = RetrievedDocument(
        document=Mock(),
        score=0.95,
    )

    rag_pipeline = Mock()
    rag_pipeline.answer.return_value = Mock(
        answer="AgentSieve uses evaluation-driven development.",
        sources=(source,),
    )

    graph = agent_graph.build_agent_graph(rag_pipeline=rag_pipeline)

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="How does AgentSieve work?"),
            ],
            "mode": agent_graph.ExecutionMode.RAG,
        }
    )

    rag_pipeline.answer.assert_called_once_with("How does AgentSieve work?")

    assert result["answer"] == "AgentSieve uses evaluation-driven development."
    assert result["sources"] == [source]

    assert len(result["messages"]) == 2
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == result["answer"]


def test_rag_node_rejects_empty_messages():
    """RAG should reject an empty message history."""

    with pytest.raises(ValueError, match="at least one message"):
        agent_graph.rag_node(
            {"messages": []},
            Mock(),
        )


def test_rag_node_rejects_non_text_question():
    """RAG should reject non-text message content."""

    with pytest.raises(ValueError, match="non-empty text question"):
        agent_graph.rag_node(
            {"messages": [HumanMessage(content=[{"type": "text", "text": "Hello"}])]},
            Mock(),
        )
