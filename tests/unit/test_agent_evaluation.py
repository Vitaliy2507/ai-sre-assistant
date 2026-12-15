from dataclasses import replace

import pytest

from app.agent import InvestigationMetrics, InvestigationResult, InvestigationStatus
from app.evaluation.agent import AgentCriteria, availability_error, evaluate_result


@pytest.fixture
def criteria() -> AgentCriteria:
    return AgentCriteria(
        status=InvestigationStatus.COMPLETED,
        min_iterations=2,
        max_iterations=5,
        min_executed=1,
        max_invalid=0,
        max_failed=0,
        max_rejected=0,
        require_report=True,
    )


@pytest.fixture
def completed() -> InvestigationResult:
    return InvestigationResult(
        InvestigationStatus.COMPLETED,
        iterations=2,
        report="An incident report",
        metrics=InvestigationMetrics(tool_requests=1, executed=1, mcp_attempts=1),
    )


@pytest.mark.parametrize("iterations", [2, 5])
def test_valid_results_pass_all_rules(criteria, completed, iterations) -> None:
    checks = evaluate_result(replace(completed, iterations=iterations), criteria)
    assert len(checks) == 7
    assert all(check.passed for check in checks)


@pytest.mark.parametrize(
    ("changes", "failed_check"),
    [
        ({"status": InvestigationStatus.FAILED}, "status"),
        ({"iterations": 1}, "iterations"),
        ({"iterations": 6}, "iterations"),
        ({"report": "  "}, "report present"),
        ({"metrics": InvestigationMetrics(tool_requests=1, cached=1)}, "executed"),
        ({"metrics": InvestigationMetrics(executed=1, invalid=1)}, "invalid"),
        ({"metrics": InvestigationMetrics(executed=1, failed=1)}, "failed"),
        ({"metrics": InvestigationMetrics(executed=1, rejected=1)}, "rejected"),
    ],
)
def test_failed_rule_is_reported(criteria, completed, changes, failed_check) -> None:
    checks = evaluate_result(replace(completed, **changes), criteria)
    assert [check.name for check in checks if not check.passed] == [failed_check]


def test_report_is_optional_when_the_case_does_not_require_it(criteria, completed) -> None:
    updated = criteria.model_copy(update={"require_report": False})
    checks = evaluate_result(replace(completed, report=None), updated)
    assert "report present" not in {check.name for check in checks}
    assert all(check.passed for check in checks)


def test_partial_report_does_not_pass_completed_criteria(criteria, completed) -> None:
    partial = replace(
        completed, status=InvestigationStatus.PARTIAL, error="Tool call budget exceeded"
    )

    assert availability_error(partial) is None
    checks = evaluate_result(partial, criteria)
    assert [(check.name, check.actual) for check in checks if not check.passed] == [
        ("status", "partial")
    ]


@pytest.mark.parametrize(
    ("error", "category"),
    [
        ("LLM request failed: LLM provider returned HTTP 404", "MODEL UNAVAILABLE"),
        ("LLM request failed: Ollama request timed out", "INFRASTRUCTURE ERROR"),
        ("RAG context retrieval failed: timeout", "INFRASTRUCTURE ERROR"),
        ("MCP tool discovery failed: timeout", "INFRASTRUCTURE ERROR"),
        ("LLM request failed: Ollama returned invalid JSON", None),
        ("Unauthorized tool requested: restart_service", None),
    ],
)
def test_availability_errors_are_distinguished_from_behavior_failures(error, category) -> None:
    result = InvestigationResult(InvestigationStatus.FAILED, iterations=1, error=error)
    problem = availability_error(result)
    if category is None:
        assert problem is None
    else:
        assert problem is not None and problem.startswith(category)
