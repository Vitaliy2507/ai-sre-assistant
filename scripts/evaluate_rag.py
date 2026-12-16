import asyncio
import json
from pathlib import Path

from app.llm import DataSanitizer
from app.rag.retriever import RunbookRetriever


DATASET_PATH = Path("data/evaluation/rag_dataset.json")


async def main():
    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    retriever = RunbookRetriever()
    sanitizer = DataSanitizer()

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for case in dataset:
        results = await retriever.search(
            query=case["query"],
            service=case["service"],
        )

        expected = set(case["expected_runbooks"])
        actual = {
            result.runbook.id for result in results
        }

        tp = len(expected & actual)
        fp = len(actual - expected)
        fn = len(expected - actual)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        print(f"\nQuery: {sanitizer.sanitize_text(case['query'])}")
        print(f"Expected: {sorted(expected)}")
        print(f"Actual:   {sorted(actual)}")
        print(f"TP: {tp} | FP: {fp} | FN: {fn}")
        print(
            "PASS" if expected == actual else "FAIL"
        )

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    print("\n--- RAG Evaluation Summary ---")
    print(f"Queries:   {len(dataset)}")
    print(f"TP:        {total_tp}")
    print(f"FP:        {total_fp}")
    print(f"FN:        {total_fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    quality_gate_passed = (
    precision >= 0.90
    and recall >= 0.80
    and f1 >= 0.85
)

    if quality_gate_passed:
        print("\nQuality Gate: PASSED")
        return 0

    print("\nQuality Gate: FAILED")
    return 1

if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
