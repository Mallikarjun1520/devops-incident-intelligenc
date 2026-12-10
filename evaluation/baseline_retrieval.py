
import json
import time
import csv
from pathlib import Path
from datetime import datetime, timezone

from app.config import get_settings
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService
from app.services.parser import parse_incident


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "evaluation" / "devops_golden_evaluation_50.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


def load_dataset(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_number}: {exc}"
                    )

    return records


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {DATASET_PATH}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading evaluation dataset...")
    dataset = load_dataset(DATASET_PATH)
    print(f"Loaded {len(dataset)} evaluation cases.")

    print("\nInitializing existing retrieval system...")
    settings = get_settings()
    embedder = EmbeddingService(settings.embedding_model)
    retriever = RetrievalService(settings, embedder)

    if not retriever.ping():
        raise RuntimeError("ChromaDB is unavailable.")

    collection_count = retriever.count()
    print(f"Historical incidents indexed: {collection_count}")

    if collection_count == 0:
        raise RuntimeError("ChromaDB collection is empty.")

    results = []

    print("\nRunning retrieval evaluation...\n")

    for index, case in enumerate(dataset, start=1):
        case_id = case["case_id"]
        incident_text = case["incident_input"]

        parsed = parse_incident(
            incident_text,
            settings.llm_input_chars
        )

        start_time = time.perf_counter()

        # Request top 5 using the existing retrieval implementation.
        retrieved = retriever.retrieve_similar_incidents(
            parsed.retrieval_query,
            top_k=5
        )

        elapsed_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

        retrieved_data = [
            {
                "rank": rank,
                "incident_id": item.incident_id,
                "title": item.title,
                "similarity": item.similarity,
                "distance": item.distance
            }
            for rank, item in enumerate(retrieved, start=1)
        ]

        result = {
            "case_id": case_id,
            "expected_root_cause": case["expected_root_cause"],
            "expected_severity": case["expected_severity"],
            "retrieval_query": parsed.retrieval_query,
            "retrieved_count": len(retrieved_data),
            "top_1": retrieved_data[:1],
            "top_3": retrieved_data[:3],
            "top_5": retrieved_data[:5],
            "retrieval_time_ms": elapsed_ms,
            "empty_retrieval": len(retrieved_data) == 0
        }

        results.append(result)

        print(
            f"[{index:02d}/{len(dataset)}] "
            f"{case_id} | "
            f"Retrieved: {len(retrieved_data)} | "
            f"Time: {elapsed_ms} ms"
        )

    # Save detailed JSON results.
    json_path = RESULTS_DIR / "baseline_retrieval_results.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    # Save a compact CSV for inspection.
    csv_path = RESULTS_DIR / "baseline_retrieval_results.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "case_id",
                "expected_root_cause",
                "expected_severity",
                "retrieved_count",
                "top_1",
                "top_3",
                "top_5",
                "retrieval_time_ms",
                "empty_retrieval"
            ]
        )

        writer.writeheader()

        for item in results:
            row = item.copy()

            for key in ["top_1", "top_3", "top_5"]:
                row[key] = json.dumps(row[key], ensure_ascii=False)

            row.pop("retrieval_query")
            writer.writerow(row)

    empty_count = sum(
        item["empty_retrieval"] for item in results
    )

    average_time = round(
        sum(item["retrieval_time_ms"] for item in results)
        / len(results),
        2
    )

    summary = {
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(results),
        "historical_incidents": collection_count,
        "empty_retrieval_cases": empty_count,
        "non_empty_retrieval_cases": len(results) - empty_count,
        "average_retrieval_time_ms": average_time,
        "retrieval_method": "Existing MiniLM + ChromaDB cosine retrieval",
        "top_k": 5,
        "min_similarity": settings.min_similarity,
        "note": (
            "Recall@K is not calculated because relevant historical "
            "incident IDs have not been annotated."
        )
    }

    summary_path = RESULTS_DIR / "baseline_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n========== BASELINE COMPLETE ==========")
    print(f"Total cases: {len(results)}")
    print(f"Empty retrievals: {empty_count}")
    print(f"Average retrieval time: {average_time} ms")
    print(f"\nResults saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
