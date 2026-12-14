"""Domain models for agent evaluation results."""

from datetime import datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class MetricResult(BaseModel):
    """Result of evaluating an individual metric."""

    name: str
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    reasoning: str | None = None


class EvaluationResult(BaseModel):
    """Aggregated evaluation result for an agent execution."""

    id: UUID = Field(default_factory=uuid4)
    trace_id: UUID
    evaluated_at: datetime
    overall_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    metrics: list[MetricResult] = Field(default_factory=list)
    evaluator: str
