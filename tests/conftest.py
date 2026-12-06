"""Shared pytest fixtures for AgentSieve tests."""

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

from agentsieve.telemetry.in_memory_collector import InMemoryTraceCollector
from agentsieve.telemetry.tracer import configure_tracing


class ToolCapableFakeModel(FakeMessagesListChatModel):
    """Fake chat model supporting LangChain agent tool binding."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        """Accept tool definitions and return this deterministic model."""
        return self


@pytest.fixture
def tool_capable_fake_model():
    """Provide a factory for deterministic tool-capable chat models."""

    def create_model(responses):
        return ToolCapableFakeModel(responses=responses)

    return create_model


@pytest.fixture(scope="session")
def tracing_collector() -> InMemoryTraceCollector:
    """Configure OpenTelemetry once for the entire test session."""
    collector = InMemoryTraceCollector()
    configure_tracing(collector)
    return collector


@pytest.fixture
def trace_collector(
    tracing_collector: InMemoryTraceCollector,
) -> InMemoryTraceCollector:
    """Provide a clean trace collector for each test."""
    tracing_collector.records.clear()
    return tracing_collector
