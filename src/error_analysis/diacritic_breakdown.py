
import csv
import json
import unicodedata
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    ROOT
    / "results"
    / "metrics"
    / "final"
    / "qwen-0.5b-main-5000_test_2500_v1"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "error_analysis"
    / "diacritic_breakdown"
)

MARKS = {
    "\u064E": "Fatha",
    "\u064F": "Damma",
    "\u0650": "Kasra",
    "\u0652": "Sukun",
    "\u0651": "Shadda",
    "\u064B": "Fathatan",
    "\u064C": "Dammatan",
    "\u064D": "Kasratan",
}


def parse_characters(text):

    text = unicodedata.normalize("NFC", text)

    characters = []

    for char in text:

        if char in MARKS:

            if characters:
                characters[-1][1].add(char)

        else:

            characters.append(
                [char, set()]
            )

    return characters


def is_arabic_letter(char):

    return (
        unicodedata.category(char).startswith("L")
        and "ARABIC" in unicodedata.name(char, "")
    )


def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        numerator / denominator * 100,
        4
    )


def analyze(records, valid_only=False):

    stats = {
        name: Counter()
        for name in MARKS.values()
    }

    included = 0
    excluded = 0
    total_letters = 0
    incorrect_letters = 0

    for record in records:

        if valid_only and not record["valid"]:

            excluded += 1
            continue

        included += 1

        reference = parse_characters(
            record["reference"]
        )

        prediction = parse_characters(
            record["scorer_prediction"]
        )

        reference_base = [
            char for char, _ in reference
        ]

        prediction_base = [
            char for char, _ in prediction
        ]

        if reference_base != prediction_base:

            raise ValueError(
                "Unaligned scorer prediction: "
                + str(record["id"])
            )

        for gold, predicted in zip(
            reference,
            prediction,
        ):

            letter, gold_marks = gold
            _, predicted_marks = predicted

            if not is_arabic_letter(letter):
                continue

            total_letters += 1

            incorrect_letters += int(
                gold_marks != predicted_marks
            )

            for mark, name in MARKS.items():

                expected = mark in gold_marks
                produced = mark in predicted_marks

                if expected:
                    stats[name]["support"] += 1

                if expected and produced:
                    stats[name]["tp"] += 1

                elif expected and not produced:
                    stats[name]["fn"] += 1

                elif produced and not expected:
                    stats[name]["fp"] += 1

    rows = []

    for name, counts in stats.items():

        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]

        rows.append({
            "diacritic": name,
            "gold_count": counts["support"],
            "predicted_count": tp + fp,
            "correct_count": tp,
            "missing_count": fn,
            "extra_count": fp,
            "precision_percent": percentage(
                tp, tp + fp
            ),
            "recall_percent": percentage(
                tp, tp + fn
            ),
            "f1_percent": percentage(
                2 * tp,
                2 * tp + fp + fn
            ),
            "error_rate_percent": percentage(
                fn, tp + fn
            ),
        })

    return {
        "scope": (
            "valid_only"
            if valid_only
            else "all_samples_with_fallback"
        ),
        "included_samples": included,
        "excluded_samples": excluded,
        "arabic_letters": total_letters,
        "incorrect_letter_positions":
            incorrect_letters,
        "character_mark_set_error_percent":
            percentage(
                incorrect_letters,
                total_letters
            ),
        "per_diacritic": rows,
    }


def save_csv(path, rows):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Verify basic diacritic behavior.
    assert parse_characters("مَّ") == (
        parse_characters("مَّ")
    )

    combined = parse_characters("مَّ")

    assert combined[0][1] == {
        "\u0651",
        "\u064E",
    }

    systems = [
        "no-diacritics",
        "zero-shot",
        "fine-tuned",
    ]

    all_reports = {}

    for system in systems:

        path = (
            RESULTS_DIR
            / system
            / "predictions.jsonl"
        )

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            records = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        if len(records) != 2500:

            raise ValueError(
                f"{system}: expected 2500 records"
            )

        report_all = analyze(
            records,
            valid_only=False,
        )

        report_valid = analyze(
            records,
            valid_only=True,
        )

        all_reports[system] = {
            "all": report_all,
            "valid_only": report_valid,
        }

        save_csv(
            OUTPUT_DIR / f"{system}_all.csv",
            report_all["per_diacritic"],
        )

        save_csv(
            OUTPUT_DIR / f"{system}_valid.csv",
            report_valid["per_diacritic"],
        )

    report_path = (
        OUTPUT_DIR
        / "diacritic_analysis.json"
    )

    report_path.write_text(
        json.dumps(
            all_reports,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("BONUS 1 - DIACRITIC ERROR ANALYSIS")
    print("=" * 65)

    for scope in ["all", "valid_only"]:

        report = all_reports[
            "fine-tuned"
        ][scope]

        print("\nScope:", scope)

        print(
            "Included samples:",
            report["included_samples"],
        )

        print(
            f"\n{'Diacritic':<12}"
            f"{'Gold':>10}"
            f"{'Correct':>10}"
            f"{'Missing':>10}"
            f"{'Extra':>10}"
            f"{'F1 %':>12}"
        )

        for row in report["per_diacritic"]:

            f1 = row["f1_percent"]

            f1_display = (
                f"{f1:.2f}"
                if f1 is not None
                else "N/A"
            )

            print(
                f"{row['diacritic']:<12}"
                f"{row['gold_count']:>10}"
                f"{row['correct_count']:>10}"
                f"{row['missing_count']:>10}"
                f"{row['extra_count']:>10}"
                f"{f1_display:>12}"
            )

    print("\nAnalysis completed!")
    print("Results:", report_path)


if __name__ == "__main__":
    main()
