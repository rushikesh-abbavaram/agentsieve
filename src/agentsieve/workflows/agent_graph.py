"""LangGraph workflow definitions for the AgentSieve agent runtime."""

from functools import partial
from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from opentelemetry import trace

from agentsieve.agents.tools import calculator
from agentsieve.telemetry.tool_tracer import tool_tracing_middleware

_TOOLS = (calculator,)
tracer = trace.get_tracer("agentsieve.agent")


class AgentState(TypedDict):
    """State carried through the AgentSieve agent workflow."""

    messages: Annotated[list[BaseMessage], add_messages]


def get_model() -> BaseChatModel:
    """Create the configured, unbound chat model."""

    return ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
    )


def build_general_agent(model: BaseChatModel | None = None):
    """Build the LangChain agent responsible for general tool execution."""

    return create_agent(
        model=model if model is not None else get_model(),
        tools=list(_TOOLS),
        middleware=[tool_tracing_middleware],
    )


def agent_node(state: AgentState, general_agent) -> dict[str, list[BaseMessage]]:
    """Invoke the general-purpose agent using the current conversation state."""

    with tracer.start_as_current_span("agent") as span:
        span.set_attribute("agent.node", "agent")
        span.set_attribute("agent.message_count", len(state["messages"]))

        result = general_agent.invoke({"messages": state["messages"]})

        new_messages = result["messages"][len(state["messages"]) :]

        return {"messages": new_messages}


def build_agent_graph():
    """Build and compile the AgentSieve general-purpose agent workflow."""

    general_agent = build_general_agent()

    graph = StateGraph(AgentState)
    graph.add_node(
        "agent",
        partial(agent_node, general_agent=general_agent),
    )
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)

    return graph.compile()
