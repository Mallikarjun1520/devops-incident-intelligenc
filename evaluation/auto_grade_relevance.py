 
import csv
import json
import random
from pathlib import Path

import numpy as np

from app.config import load_settings
from app.services.embedding_service import EmbeddingService


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "evaluation" / "results"

BASELINE_FILE = RESULTS_DIR / "baseline_retrieval_results.json"
GOLDEN_FILE = ROOT / "evaluation" / "devops_golden_evaluation_50.jsonl"

INCIDENT_FILES = [
    ROOT / "data" / "incidents" / "curated_incidents.json",
    ROOT / "data" / "incidents" / "mvp_incidents.json",
]

OUTPUT_FILE = RESULTS_DIR / "auto_relevance_grades.csv"
REVIEW_FILE = RESULTS_DIR / "manual_review.csv"
SUMMARY_FILE = RESULTS_DIR / "grading_summary.json"

# Initial heuristic thresholds. These are NOT calibrated ground truth.
THRESHOLDS = {
    3: 0.70,
    2: 0.58,
    1: 0.45,
}

REVIEW_MARGIN = 0.025
VALIDATION_SAMPLE_PER_GRADE = 5
RANDOM_SEED = 42


def load_incidents():
    incidents = {}

    for path in INCIDENT_FILES:
        with path.open(encoding="utf-8") as file:
            records = json.load(file)

        for incident in records:
            incidents[incident["incident_id"]] = incident

    return incidents


def load_golden_cases():
    cases = []

    with GOLDEN_FILE.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                cases.append(json.loads(line))

    return {case["case_id"]: case for case in cases}


def grade_similarity(score):
    if score >= THRESHOLDS[3]:
        return 3
    if score >= THRESHOLDS[2]:
        return 2
    if score >= THRESHOLDS[1]:
        return 1
    return 0


def near_threshold(score):
    return any(
        abs(score - threshold) <= REVIEW_MARGIN
        for threshold in THRESHOLDS.values()
    )


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading evaluation data...")

    with BASELINE_FILE.open(encoding="utf-8") as file:
        baseline = json.load(file)

    golden = load_golden_cases()
    incidents = load_incidents()

    rows = []

    for result in baseline:
        case_id = result["case_id"]
        case = golden.get(case_id)

        if case is None:
            print(f"WARNING: Missing golden case {case_id}")
            continue

        for retrieved in result.get("top_5", []):
            incident_id = retrieved["incident_id"]
            incident = incidents.get(incident_id)

            if incident is None:
                print(f"WARNING: Missing incident {incident_id}")
                continue

            rows.append({
                "case_id": case_id,
                "expected_root_cause": case["expected_root_cause"],
                "incident_id": incident_id,
                "title": incident.get("title", ""),
                "candidate_root_cause": incident.get("root_cause", ""),
                "retrieval_rank": retrieved["rank"],
                "retrieval_similarity": retrieved["similarity"],
            })

    print(f"Prepared {len(rows)} candidate comparisons.")
    print("Loading existing MiniLM embedding model...")

    settings = load_settings()
    embedder = EmbeddingService(settings.embedding_model)

    expected_texts = [row["expected_root_cause"] for row in rows]
    candidate_texts = [row["candidate_root_cause"] for row in rows]

    print("Generating root-cause embeddings...")

    expected_vectors = np.asarray(embedder.embed(expected_texts))
    candidate_vectors = np.asarray(embedder.embed(candidate_texts))

    # Embeddings are normalized by the existing embedding service.
    similarities = np.sum(expected_vectors * candidate_vectors, axis=1)

    for row, score in zip(rows, similarities):
        score = float(score)
        proposed_grade = grade_similarity(score)

        row["root_cause_similarity"] = round(score, 4)
        row["proposed_grade"] = proposed_grade
        row["manual_review"] = near_threshold(score)
        row["review_reason"] = (
            "Near grading threshold"
            if near_threshold(score)
            else ""
        )

    # Write all proposed grades.
    columns = list(rows[0].keys())

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    # Include a small deterministic validation sample from every grade.
    random.seed(RANDOM_SEED)
    review_rows = [
        row for row in rows if row["manual_review"]
    ]

    for grade in range(4):
        candidates = [
            row for row in rows
            if row["proposed_grade"] == grade
            and not row["manual_review"]
        ]

        sample = random.sample(
            candidates,
            min(VALIDATION_SAMPLE_PER_GRADE, len(candidates))
        )

        for row in sample:
            row["manual_review"] = True
            row["review_reason"] = "Validation sample"

            if row not in review_rows:
                review_rows.append(row)

    review_columns = columns

    with REVIEW_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=review_columns)
        writer.writeheader()
        writer.writerows(review_rows)

    grade_counts = {
        str(grade): sum(
            row["proposed_grade"] == grade for row in rows
        )
        for grade in range(4)
    }

    summary = {
        "evaluation_cases": len(golden),
        "retrieved_incidents_compared": len(rows),
        "grading_method": "MiniLM cosine similarity of expected and candidate root causes",
        "thresholds": {
            "grade_3": f">= {THRESHOLDS[3]}",
            "grade_2": f">= {THRESHOLDS[2]}",
            "grade_1": f">= {THRESHOLDS[1]}",
            "grade_0": f"< {THRESHOLDS[1]}",
        },
        "thresholds_are_calibrated": False,
        "proposed_grade_distribution": grade_counts,
        "manual_review_count": len(review_rows),
        "mean_root_cause_similarity": round(
            float(np.mean(similarities)), 4
        ),
        "outputs": [
            str(OUTPUT_FILE),
            str(REVIEW_FILE),
            str(SUMMARY_FILE),
        ],
    }

    with SUMMARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nGrading completed.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
