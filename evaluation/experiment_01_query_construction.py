
import csv
import json
import re
import time
from pathlib import Path
from datetime import datetime, timezone

from app.config import get_settings
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService
from app.services.parser import parse_incident


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "evaluation" / "devops_golden_evaluation_50.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results" / "experiment_01"

TOP_K = 5
MAX_QUERY_CHARS = 1000

# Keep diagnostic evidence while removing timestamps and routine log noise.
EVIDENCE_PATTERNS = [
    re.compile(
        r"\b(?:OOMKilled|CrashLoopBackOff|ImagePullBackOff|"
        r"connection refused|connection reset|timed? out|timeout|"
        r"deadlock|access denied|unauthorized|forbidden|"
        r"no space left|disk full|too many connections|"
        r"certificate expired|NXDOMAIN|throttling)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:usage|limit|max_connections|active_connections|"
        r"idle_in_transaction|waiting_queries|restarts|"
        r"latency|error rate|error_rate|deadlocks_total|"
        r"replication lag|memory usage|cpu usage)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:HTTP\s*[45]\d\d|exit code\s*137|"
        r"\d+(?:\.\d+)?\s*(?:ms|Mi|Gi|GB|MB|%))\b",
        re.IGNORECASE,
    ),
]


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


def extract_diagnostic_evidence(cleaned_text):
    """Select evidence directly from incident input, without using evaluation labels."""

    selected = []
    seen = set()

    for raw_line in cleaned_text.splitlines():
        line = raw_line.strip()

        if not line:
            continue

        # Ignore routine informational lines unless they contain diagnostic evidence.
        if not any(pattern.search(line) for pattern in EVIDENCE_PATTERNS):
            continue

        # Avoid duplicating identical evidence.
        normalized = line.lower()

        if normalized not in seen:
            selected.append(line)
            seen.add(normalized)

    return selected


def build_compact_query(parsed):
    """Build a compact, deterministic diagnostic query from parsed incident data."""

    sections = []

    if parsed.error_types:
        sections.append(
            "Error signals: " + ", ".join(parsed.error_types)
        )

    if parsed.affected_components:
        sections.append(
            "Affected components: "
            + ", ".join(parsed.affected_components)
        )

    if parsed.category:
        sections.append("Category: " + parsed.category)

    if parsed.service:
        sections.append("Service: " + parsed.service)

    if parsed.environment:
        sections.append("Environment: " + parsed.environment)

    evidence = extract_diagnostic_evidence(parsed.cleaned_text)

    if evidence:
        sections.append(
            "Diagnostic evidence: " + " | ".join(evidence)
        )

    return "\n".join(sections)[:MAX_QUERY_CHARS]


def retrieve_and_format(retriever, query):
    start = time.perf_counter()

    retrieved = retriever.retrieve_similar_incidents(
        query,
        top_k=TOP_K
    )

    elapsed_ms = round(
        (time.perf_counter() - start) * 1000,
        2
    )

    data = [
        {
            "rank": rank,
            "incident_id": item.incident_id,
            "title": item.title,
            "similarity": item.similarity,
            "distance": item.distance
        }
        for rank, item in enumerate(retrieved, start=1)
    ]

    return data, elapsed_ms


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(DATASET_PATH)

    print(f"Evaluation cases loaded: {len(dataset)}")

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

    print("\nRunning Experiment 1: Query Construction\n")

    for index, case in enumerate(dataset, start=1):
        case_id = case["case_id"]

        parsed = parse_incident(
            case["incident_input"],
            settings.llm_input_chars
        )

        baseline_query = parsed.retrieval_query
        compact_query = build_compact_query(parsed)

        baseline_results, baseline_time = retrieve_and_format(
            retriever,
            baseline_query
        )

        experiment_results, experiment_time = retrieve_and_format(
            retriever,
            compact_query
        )

        result = {
            "case_id": case_id,
            "baseline": {
                "query": baseline_query,
                "retrieved_count": len(baseline_results),
                "retrieved": baseline_results,
                "retrieval_time_ms": baseline_time
            },
            "experiment_01": {
                "query": compact_query,
                "retrieved_count": len(experiment_results),
                "retrieved": experiment_results,
                "retrieval_time_ms": experiment_time
            }
        }

        results.append(result)

        print(
            f"[{index:02d}/{len(dataset)}] {case_id} | "
            f"Baseline: {len(baseline_results)} | "
            f"Experiment: {len(experiment_results)} | "
            f"Times: {baseline_time}/{experiment_time} ms"
        )

    json_path = RESULTS_DIR / "experiment_01_results.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    csv_path = RESULTS_DIR / "experiment_01_results.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "case_id",
                "baseline_count",
                "experiment_count",
                "baseline_top_1",
                "experiment_top_1",
                "baseline_top_5",
                "experiment_top_5",
                "baseline_time_ms",
                "experiment_time_ms"
            ]
        )

        writer.writeheader()

        for item in results:
            baseline = item["baseline"]["retrieved"]
            experiment = item["experiment_01"]["retrieved"]

            writer.writerow({
                "case_id": item["case_id"],
                "baseline_count": len(baseline),
                "experiment_count": len(experiment),
                "baseline_top_1": (
                    baseline[0]["incident_id"] if baseline else ""
                ),
                "experiment_top_1": (
                    experiment[0]["incident_id"] if experiment else ""
                ),
                "baseline_top_5": json.dumps(
                    [x["incident_id"] for x in baseline]
                ),
                "experiment_top_5": json.dumps(
                    [x["incident_id"] for x in experiment]
                ),
                "baseline_time_ms": item["baseline"]["retrieval_time_ms"],
                "experiment_time_ms": item["experiment_01"]["retrieval_time_ms"]
            })

    summary = {
        "experiment": "Experiment 1 - Query Construction",
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(results),
        "historical_incidents": collection_count,
        "top_k": TOP_K,
        "min_similarity": settings.min_similarity,
        "baseline_average_time_ms": round(
            sum(x["baseline"]["retrieval_time_ms"] for x in results)
            / len(results), 2
        ),
        "experiment_average_time_ms": round(
            sum(x["experiment_01"]["retrieval_time_ms"] for x in results)
            / len(results), 2
        ),
        "baseline_empty_retrievals": sum(
            not x["baseline"]["retrieved"] for x in results
        ),
        "experiment_empty_retrievals": sum(
            not x["experiment_01"]["retrieved"] for x in results
        ),
        "note": (
            "Retrieval outputs are saved for relevance grading. "
            "Retrieval count and latency alone do not establish relevance."
        )
    }

    summary_path = RESULTS_DIR / "experiment_01_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n========== EXPERIMENT 1 COMPLETE ==========")
    print(f"Cases evaluated: {len(results)}")
    print(f"Baseline average: {summary['baseline_average_time_ms']} ms")
    print(f"Experiment average: {summary['experiment_average_time_ms']} ms")
    print(f"Results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
