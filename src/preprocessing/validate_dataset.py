import json
import hashlib
import subprocess
from collections import Counter
from pathlib import Path

from src.preprocessing.arabic_utils import (
    has_diacritics,
    validate_base_letters,
)

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"
REPORT_DIR = ROOT_DIR / "results" / "reports"

EXPECTED_COUNTS = {
    "train": 50000,
    "validation": 2500,
    "test": 2500,
}


def normalize_for_comparison(text):
    """Normalize whitespace for duplicate detection."""
    return " ".join(text.split())


def file_sha256(path):
    """Generate a fingerprint for reproducibility."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_split(split, expected_count):

    path = DATA_DIR / f"{split}.jsonl"

    report = {
        "expected_samples": expected_count,
        "total_samples": 0,
        "malformed_samples": 0,
        "empty_samples": 0,
        "input_contains_diacritics": 0,
        "output_without_diacritics": 0,
        "base_letter_mismatches": 0,
        "duplicate_ids": 0,
        "duplicate_inputs": 0,
        "sha256": file_sha256(path),
    }

    ids = set()
    inputs = Counter()

    with path.open("r", encoding="utf-8") as file:

        for line in file:

            report["total_samples"] += 1

            try:
                sample = json.loads(line)

                required_fields = (
                    "id",
                    "instruction",
                    "input",
                    "output",
                )

                if not all(
                    isinstance(sample.get(field), str)
                    for field in required_fields
                ):
                    report["malformed_samples"] += 1
                    continue

            except (json.JSONDecodeError, AttributeError):
                report["malformed_samples"] += 1
                continue

            sample_id = sample["id"]
            input_text = sample["input"]
            output_text = sample["output"]

            if sample_id in ids:
                report["duplicate_ids"] += 1

            ids.add(sample_id)

            if not input_text.strip() or not output_text.strip():
                report["empty_samples"] += 1

            if has_diacritics(input_text):
                report["input_contains_diacritics"] += 1

            if not has_diacritics(output_text):
                report["output_without_diacritics"] += 1

            if not validate_base_letters(
                input_text,
                output_text
            ):
                report["base_letter_mismatches"] += 1

            normalized_input = normalize_for_comparison(
                input_text
            )

            inputs[normalized_input] += 1

    report["duplicate_inputs"] = sum(
        count - 1
        for count in inputs.values()
        if count > 1
    )

    report["count_matches"] = (
        report["total_samples"] == expected_count
    )

    critical_checks = [
        "malformed_samples",
        "empty_samples",
        "input_contains_diacritics",
        "base_letter_mismatches",
        "duplicate_ids",
    ]

    report["passed"] = (
        report["count_matches"]
        and all(
            report[key] == 0
            for key in critical_checks
        )
    )

    return report, set(inputs)


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    reports = {}
    split_inputs = {}

    print("=" * 55)
    print("TASHKEELA DATASET VALIDATION")
    print("=" * 55)

    for split, expected_count in EXPECTED_COUNTS.items():

        report, inputs = validate_split(
            split,
            expected_count
        )

        reports[split] = report
        split_inputs[split] = inputs

        print(f"\n[{split.upper()}]")

        for key, value in report.items():
            print(f"{key}: {value}")

    leakage = {
        "train_validation_overlap": len(
            split_inputs["train"]
            & split_inputs["validation"]
        ),
        "train_test_overlap": len(
            split_inputs["train"]
            & split_inputs["test"]
        ),
        "validation_test_overlap": len(
            split_inputs["validation"]
            & split_inputs["test"]
        ),
    }

    print("\n" + "=" * 55)
    print("DATA LEAKAGE CHECK")
    print("=" * 55)

    for key, value in leakage.items():
        print(f"{key}: {value}")

    try:
        revision = subprocess.check_output(
            [
                "git", "-C",
                str(ROOT_DIR / "data/raw/tashkeela"),
                "rev-parse", "HEAD"
            ],
            text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"

    all_splits_passed = all(
        report["passed"]
        for report in reports.values()
    )

    no_overlap = all(
        value == 0
        for value in leakage.values()
    )

    final_report = {
        "dataset": "Tashkeela Benchmark - Fadel et al. 2019",
        "dataset_revision": revision,
        "splits": reports,
        "leakage": leakage,
        "all_splits_passed": all_splits_passed,
        "no_detected_exact_overlap": no_overlap,
    }

    report_path = REPORT_DIR / "dataset_validation.json"

    report_path.write_text(
        json.dumps(
            final_report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 55)

    if all_splits_passed and no_overlap:
        print("DATASET VALIDATION PASSED!")
    else:
        print("DATASET REQUIRES REVIEW!")

    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()