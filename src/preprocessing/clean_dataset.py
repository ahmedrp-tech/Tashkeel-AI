import json
from pathlib import Path

from src.preprocessing.validate_dataset import (
    normalize_for_comparison,
    file_sha256,
)

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"
REPORT_DIR = ROOT_DIR / "results" / "reports"


def load_jsonl(path):
    """Load JSONL dataset."""

    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_jsonl(samples, path):
    """Save dataset in JSONL format."""

    with path.open("w", encoding="utf-8") as file:

        for sample in samples:
            file.write(
                json.dumps(
                    sample,
                    ensure_ascii=False
                ) + "\n"
            )


def get_input_key(sample):
    """Create a normalized input comparison key."""

    return normalize_for_comparison(
        sample["input"]
    )


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train = load_jsonl(DATA_DIR / "train.jsonl")

    validation = load_jsonl(
        DATA_DIR / "validation.jsonl"
    )

    test = load_jsonl(DATA_DIR / "test.jsonl")

    validation_inputs = {
        get_input_key(sample)
        for sample in validation
    }

    test_inputs = {
        get_input_key(sample)
        for sample in test
    }

    seen_inputs = set()
    cleaned_train = []

    removed_duplicates = []
    removed_validation_overlap = []
    removed_test_overlap = []

    for sample in train:

        key = get_input_key(sample)

        if key in test_inputs:
            removed_test_overlap.append(
                sample["id"]
            )
            continue

        if key in validation_inputs:
            removed_validation_overlap.append(
                sample["id"]
            )
            continue

        if key in seen_inputs:
            removed_duplicates.append(
                sample["id"]
            )
            continue

        seen_inputs.add(key)
        cleaned_train.append(sample)

    output_path = DATA_DIR / "train_clean.jsonl"

    save_jsonl(
        cleaned_train,
        output_path
    )

    train_validation_overlap = len(
        seen_inputs & validation_inputs
    )

    train_test_overlap = len(
        seen_inputs & test_inputs
    )

    report = {
        "original_train_samples": len(train),
        "cleaned_train_samples": len(cleaned_train),

        "total_removed": (
            len(train) - len(cleaned_train)
        ),

        "removed_duplicates": len(
            removed_duplicates
        ),

        "removed_validation_overlap": len(
            removed_validation_overlap
        ),

        "removed_test_overlap": len(
            removed_test_overlap
        ),

        "removed_ids": {
            "duplicates": removed_duplicates,
            "validation_overlap":
                removed_validation_overlap,
            "test_overlap": removed_test_overlap,
        },

        "validation_samples": len(validation),
        "test_samples": len(test),

        "remaining_train_validation_overlap":
            train_validation_overlap,

        "remaining_train_test_overlap":
            train_test_overlap,

        "remaining_train_duplicates": (
            len(cleaned_train) - len(seen_inputs)
        ),

        "original_train_sha256": file_sha256(
            DATA_DIR / "train.jsonl"
        ),

        "cleaned_train_sha256": file_sha256(
            output_path
        ),

        "validation_sha256": file_sha256(
            DATA_DIR / "validation.jsonl"
        ),

        "test_sha256": file_sha256(
            DATA_DIR / "test.jsonl"
        ),
    }

    report_path = (
        REPORT_DIR / "dataset_cleaning.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("=" * 55)
    print("DATASET CLEANING REPORT")
    print("=" * 55)

    for key, value in report.items():
        if key != "removed_ids":
            print(f"{key}: {value}")

    assert train_validation_overlap == 0
    assert train_test_overlap == 0
    assert len(cleaned_train) == len(seen_inputs)

    print("\nDataset cleaning completed!")
    print(f"Cleaned Dataset: {output_path}")
    print(f"Cleaning Report: {report_path}")


if __name__ == "__main__":
    main()