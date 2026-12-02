import json
import unicodedata

from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher
from statistics import mean

from src.preprocessing.arabic_utils import (
    remove_diacritics,
    count_diacritics,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

SYSTEMS = {
    "zero_shot": (
        ROOT_DIR
        / "results/metrics/baselines"
        / "qwen-0.5b_validation_30"
        / "predictions.jsonl"
    ),

    "pilot": (
        ROOT_DIR
        / "results/metrics/fine_tuned"
        / "qwen-0.5b-pilot_validation_30"
        / "predictions.jsonl"
    ),
}

REPORT_DIR = ROOT_DIR / "results/reports"


def normalize(text):
    return unicodedata.normalize("NFC", text)


def analyze_system(path):

    with path.open("r", encoding="utf-8") as file:

        records = [
            json.loads(line)
            for line in file
        ]

    details = []
    error_counts = Counter()

    for record in records:

        original = normalize(record["input"])

        prediction = normalize(
            record["raw_prediction"]
        )

        predicted_letters = remove_diacritics(
            prediction
        )

        similarity = SequenceMatcher(
            None,
            original,
            predicted_letters,
            autojunk=False,
        ).ratio()

        length_ratio = (
            len(predicted_letters)
            / max(len(original), 1)
        )

        errors = []

        if not prediction.strip():
            errors.append("empty_output")

        if "\n" in prediction:
            errors.append("multiline_output")

        if predicted_letters != original:
            errors.append("letter_mismatch")

        if length_ratio > 1.2:
            errors.append("excessive_length")

        if length_ratio < 0.8:
            errors.append("shortened_output")

        if (
            original
            and predicted_letters.count(original) > 1
        ):
            errors.append("repeated_input")

        if count_diacritics(prediction) == 0:
            errors.append("no_diacritics")

        error_counts.update(errors)

        details.append({
            "id": record["id"],
            "input": original,
            "reference": record["reference"],
            "prediction": prediction,

            "character_similarity": round(
                similarity * 100, 2
            ),

            "length_ratio": round(
                length_ratio, 3
            ),

            "input_characters": len(original),

            "output_characters": len(
                predicted_letters
            ),

            "predicted_diacritics":
                count_diacritics(prediction),

            "reference_diacritics":
                count_diacritics(
                    record["reference"]
                ),

            "errors": errors,
        })

    report = {
        "samples": len(details),

        "average_character_similarity": round(
            mean(
                item["character_similarity"]
                for item in details
            ),
            2
        ),

        "average_length_ratio": round(
            mean(
                item["length_ratio"]
                for item in details
            ),
            3
        ),

        "average_predicted_diacritics": round(
            mean(
                item["predicted_diacritics"]
                for item in details
            ),
            2
        ),

        "average_reference_diacritics": round(
            mean(
                item["reference_diacritics"]
                for item in details
            ),
            2
        ),

        "error_counts": dict(error_counts),
    }

    return report, details


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_reports = {}
    all_details = {}

    for name, path in SYSTEMS.items():

        report, details = analyze_system(path)

        all_reports[name] = report
        all_details[name] = details

        print("\n" + "=" * 60)
        print(name.upper())
        print("=" * 60)

        print(json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ))

        print("\nPREDICTION EXAMPLES:")

        for item in details[:3]:

            print("\n" + "-" * 50)

            print("ID:", item["id"])

            print(
                "Input:",
                item["input"][:400]
            )

            print(
                "Reference:",
                item["reference"][:400]
            )

            print(
                "Prediction:",
                item["prediction"][:600]
            )

            print(
                "Similarity:",
                item["character_similarity"],
                "%"
            )

            print("Errors:", item["errors"])

    final_report = {
        "summary": all_reports,
        "details": all_details,
    }

    report_path = REPORT_DIR / "pilot_diagnosis.json"

    report_path.write_text(
        json.dumps(
            final_report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\nDiagnosis completed!")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()