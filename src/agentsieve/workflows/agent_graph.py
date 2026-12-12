"""LangGraph workflow definitions for the AgentSieve runtime."""

from enum import StrEnum
from functools import partial
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from opentelemetry import trace

from agentsieve.agents.tools import calculator
from agentsieve.rag.pipeline import RAGPipeline
from agentsieve.retrieval.retriever import RetrievedDocument
from agentsieve.telemetry.tool_tracer import tool_tracing_middleware

_TOOLS = (calculator,)
tracer = trace.get_tracer("agentsieve.agent")


class ExecutionMode(StrEnum):
    """Supported execution modes for the AgentSieve runtime."""

    AGENT = "agent"
    RAG = "rag"


class AgentState(TypedDict):
    """State carried through the AgentSieve workflow."""

    messages: Annotated[list[BaseMessage], add_messages]
    mode: NotRequired[Literal["agent", "rag"]]
    answer: NotRequired[str]
    sources: NotRequired[list[RetrievedDocument]]


class RAGNodeOutput(TypedDict):
    """Output produced by the RAG workflow node."""

    answer: str
    sources: list[RetrievedDocument]
    messages: list[BaseMessage]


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


def route_mode(state: AgentState) -> Literal["agent", "rag"]:
    """Select the execution path, defaulting to the general agent."""

    mode = state.get("mode", ExecutionMode.AGENT)

    if mode not in (ExecutionMode.AGENT, ExecutionMode.RAG):
        raise ValueError(f"Unsupported execution mode: {mode}")

    return mode


def agent_node(state: AgentState, general_agent) -> dict:
    """Invoke the general-purpose agent using the current conversation state."""

    with tracer.start_as_current_span("agent") as span:
        span.set_attribute("agent.node", "agent")
        span.set_attribute("agent.message_count", len(state["messages"]))

        result = general_agent.invoke({"messages": state["messages"]})
        new_messages = result["messages"][len(state["messages"]) :]

        return {"messages": new_messages}


def rag_node(
    state: AgentState,
    rag_pipeline: RAGPipeline,
) -> RAGNodeOutput:
    """Generate a grounded answer using the configured RAG pipeline."""

    messages = state["messages"]

    if not messages:
        raise ValueError("RAG mode requires at least one message.")

    question = messages[-1].content

    if not isinstance(question, str) or not question.strip():
        raise ValueError("RAG mode requires a non-empty text question.")

    with tracer.start_as_current_span("rag") as span:
        span.set_attribute("rag.node", "rag")
        span.set_attribute("rag.question_length", len(question))

        result = rag_pipeline.answer(question)

        return {
            "answer": result.answer,
            "sources": list(result.sources),
            "messages": [AIMessage(content=result.answer)],
        }


def build_agent_graph(
    rag_pipeline: RAGPipeline | None = None,
    model: BaseChatModel | None = None,
):
    """Build the unified general-agent and RAG workflow."""

    general_agent = build_general_agent(model=model)

    graph = StateGraph(AgentState)

    graph.add_node(
        "agent",
        partial(agent_node, general_agent=general_agent),
    )

    def run_rag(state: AgentState) -> dict:
        """Execute RAG only when its pipeline is configured."""

        if rag_pipeline is None:
            raise ValueError(
                "RAG mode requires a configured RAGPipeline. "
                "Pass rag_pipeline to build_agent_graph()."
            )

        return rag_node(state, rag_pipeline)

    graph.add_node("rag", run_rag)

    graph.add_conditional_edges(
        START,
        route_mode,
        {
            "agent": "agent",
            "rag": "rag",
        },
    )

    graph.add_edge("agent", END)
    graph.add_edge("rag", END)

    return graph.compile()
