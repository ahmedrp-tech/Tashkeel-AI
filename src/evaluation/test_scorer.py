import json
from pathlib import Path

from src.evaluation.official_scorer import (
    run_official_scorer,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR / "data/processed/validation.jsonl"
)

OUTPUT_DIR = (
    ROOT_DIR / "results/metrics/scorer_test"
)


def save_lines(path, lines):

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for line in lines:
            file.write(line + "\n")


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with DATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        samples = [
            json.loads(line)
            for line in file
        ]

    gold_lines = [
        sample["output"]
        for sample in samples
    ]

    no_diacritics_lines = [
        sample["input"]
        for sample in samples
    ]

    gold_path = OUTPUT_DIR / "gold.txt"

    baseline_path = (
        OUTPUT_DIR / "no_diacritics.txt"
    )

    save_lines(gold_path, gold_lines)

    save_lines(
        baseline_path,
        no_diacritics_lines
    )

    print("=" * 60)
    print("TEST 1: PERFECT PREDICTION")
    print("=" * 60)

    perfect_result = run_official_scorer(
        gold_path,
        gold_path
    )

    print(perfect_result)

    print("=" * 60)
    print("TEST 2: NO DIACRITICS BASELINE")
    print("=" * 60)

    baseline_result = run_official_scorer(
        gold_path,
        baseline_path
    )

    print(baseline_result)

    (
        OUTPUT_DIR / "perfect_result.txt"
    ).write_text(
        perfect_result,
        encoding="utf-8"
    )

    (
        OUTPUT_DIR / "baseline_result.txt"
    ).write_text(
        baseline_result,
        encoding="utf-8"
    )

    print("\nScorer testing completed!")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()