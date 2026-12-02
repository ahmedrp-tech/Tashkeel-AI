import json
from pathlib import Path

from src.preprocessing.arabic_utils import (
    remove_diacritics,
    validate_base_letters,
    count_diacritics,
    has_diacritics,
)

ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT_DIR / "data" / "raw" / "tashkeela" / "dataset"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

SPLITS = {
    "train": ("train.txt", 50000),
    "validation": ("val.txt", 2500),
    "test": ("test.txt", 2500),
}

INSTRUCTION = (
    "أضف التشكيل الكامل إلى النص العربي التالي "
    "دون تغيير أي حرف أو كلمة، وأعد النص فقط."
)


def prepare_split(split, filename, expected_count):

    source = RAW_DIR / filename
    destination = OUTPUT_DIR / f"{split}.jsonl"

    lines = source.read_text(
        encoding="utf-8"
    ).splitlines()

    if len(lines) != expected_count:
        raise ValueError(
            f"{split}: Expected {expected_count} "
            f"lines, found {len(lines)}"
        )

    statistics = {
        "total_samples": len(lines),
        "processed_samples": 0,
        "empty_lines": 0,
        "without_diacritics": 0,
        "total_diacritics": 0,
    }

    with destination.open(
        "w", encoding="utf-8"
    ) as output_file:

        for index, line in enumerate(lines):

            target = line
            input_text = remove_diacritics(target)

            if not target.strip():
                statistics["empty_lines"] += 1

            if not has_diacritics(target):
                statistics["without_diacritics"] += 1

            if not validate_base_letters(
                input_text, target
            ):
                raise ValueError(
                    f"Invalid sample: {split}_{index}"
                )

            sample = {
                "id": f"{split}_{index + 1}",
                "instruction": INSTRUCTION,
                "input": input_text,
                "output": target,
            }

            output_file.write(
                json.dumps(sample, ensure_ascii=False)
                + "\n"
            )

            statistics["processed_samples"] += 1
            statistics["total_diacritics"] += (
                count_diacritics(target)
            )

    print(
        f"{split}: "
        f"{statistics['processed_samples']} samples saved"
    )

    return statistics


def main():

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    report = {}

    for split, (filename, count) in SPLITS.items():

        report[split] = prepare_split(
            split, filename, count
        )

    report_path = OUTPUT_DIR / "dataset_statistics.json"

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\nDataset preparation completed!")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()