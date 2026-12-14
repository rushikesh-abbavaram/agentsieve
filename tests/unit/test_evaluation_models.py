from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agentsieve.evaluation.models import EvaluationResult, MetricResult


def test_metric_result_accepts_valid_data():
    metric = MetricResult(
        name="faithfulness",
        score=0.9,
        passed=True,
        reasoning="The answer is supported by the retrieved context.",
    )

    assert metric.name == "faithfulness"
    assert metric.score == 0.9
    assert metric.passed is True


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_metric_result_rejects_score_outside_range(score):
    with pytest.raises(ValidationError):
        MetricResult(name="faithfulness", score=score, passed=False)


def test_evaluation_result_accepts_valid_data():
    trace_id = uuid4()
    evaluated_at = datetime.now(UTC)

    result = EvaluationResult(
        trace_id=trace_id,
        evaluated_at=evaluated_at,
        overall_score=0.85,
        passed=True,
        metrics=[
            MetricResult(
                name="faithfulness",
                score=0.9,
                passed=True,
            )
        ],
        evaluator="rule_based",
    )

    assert result.trace_id == trace_id
    assert result.overall_score == 0.85
    assert result.passed is True
    assert len(result.metrics) == 1


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_evaluation_result_rejects_score_outside_range(score):
    with pytest.raises(ValidationError):
        EvaluationResult(
            trace_id=uuid4(),
            evaluated_at=datetime.now(UTC),
            overall_score=score,
            passed=False,
            evaluator="rule_based",
        )


def test_evaluation_result_generates_unique_ids():
    common_data = {
        "trace_id": uuid4(),
        "evaluated_at": datetime.now(UTC),
        "overall_score": 0.8,
        "passed": True,
        "evaluator": "rule_based",
    }

    first = EvaluationResult(**common_data)
    second = EvaluationResult(**common_data)

    assert first.id != second.id


def test_evaluation_result_defaults_to_empty_metrics():
    result = EvaluationResult(
        trace_id=uuid4(),
        evaluated_at=datetime.now(UTC),
        overall_score=0.0,
        passed=False,
        evaluator="rule_based",
    )

    assert result.metrics == []
