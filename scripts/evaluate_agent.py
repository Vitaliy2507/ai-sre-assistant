import asyncio
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from pydantic import TypeAdapter

from app.evaluation.agent import AgentCase, availability_error, evaluate_result
from app.main import open_orchestrator


DATASET_PATH = Path(__file__).resolve().parents[1] / "data/evaluation/agent_dataset.json"


async def main() -> int:
    cases = TypeAdapter(list[AgentCase]).validate_json(DATASET_PATH.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("Agent evaluation dataset is empty")

    started = perf_counter()
    passed = failed = unavailable = 0

    for case in cases:
        case_started = perf_counter()
        print(f"\n--- {case.id} ---", flush=True)
        try:
            async with open_orchestrator() as orchestrator:
                result = await orchestrator.investigate(case.request)
        except Exception as error:
            print(f"INFRASTRUCTURE ERROR (investigation could not run: {type(error).__name__})")
            unavailable += 1
        else:
            print(f"Metrics: {asdict(result.metrics)}")
            problem = availability_error(result)
            if problem is not None:
                print(problem)
                unavailable += 1
            else:
                checks = evaluate_result(result, case.criteria)
                for check in checks:
                    verdict = "PASS" if check.passed else "FAIL"
                    print(f"{verdict} {check.name}: expected {check.expected}, got {check.actual}")
                if all(check.passed for check in checks):
                    passed += 1
                else:
                    failed += 1
                if result.report:
                    print(f"Report for manual review:\n{result.report}")

        for check in case.manual_checks:
            print(f"MANUAL REVIEW (not evaluated): {check}")
        print(f"Elapsed: {perf_counter() - case_started:.2f}s")

    print(
        f"\nSummary: {len(cases)} cases, {passed} passed, {failed} failed, "
        f"{unavailable} unavailable, {perf_counter() - started:.2f}s total"
    )
    return int(bool(failed or unavailable))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
