import json
import re
import unicodedata
from pathlib import Path

from src.preprocessing.arabic_utils import (
    remove_diacritics,
)

from src.evaluation.official_scorer import (
    run_official_scorer,
)


def normalize(text):
    return unicodedata.normalize("NFC", text)


def validate_prediction(input_text, prediction):

    if not prediction.strip():
        return False, "empty_output"

    if "\n" in prediction or "\r" in prediction:
        return False, "multiline_output"

    original_letters = normalize(
        remove_diacritics(input_text)
    )

    predicted_letters = normalize(
        remove_diacritics(prediction)
    )

    if original_letters != predicted_letters:
        return False, "base_letter_mismatch"

    return True, "valid"


def save_lines(path, lines):

    with path.open("w", encoding="utf-8") as file:

        for line in lines:
            file.write(line + "\n")


def parse_scorer_output(output):

    rows = re.findall(
        r"\|\s*%\s*\|\s*([\d.]+)\s*"
        r"\|\s*([\d.]+)\s*"
        r"\|\s*([\d.]+)\s*"
        r"\|\s*([\d.]+)\s*\|",
        output
    )

    if len(rows) != 3:
        raise ValueError(
            "Unable to parse official scorer output"
        )

    metrics = {}

    for metric_name, values in zip(
        ["DER", "WER", "SER"],
        rows
    ):

        values = list(map(float, values))

        metrics[metric_name] = {
            "with_case_endings": values[0],
            "without_case_endings": values[1],
            "excluding_no_diacritic_with_ce":
                values[2],
            "excluding_no_diacritic_without_ce":
                values[3],
        }

    return metrics


def evaluate_predictions(
    samples,
    predictions,
    output_dir,
    system_name
):

    if len(samples) != len(predictions):
        raise ValueError("Sample count mismatch")

    if not samples:
        raise ValueError("No samples to evaluate")

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    gold_lines = []
    scorer_predictions = []

    valid_gold = []
    valid_predictions = []

    records = []

    invalid_count = 0
    empty_count = 0
    letter_mismatch_count = 0
    exact_count = 0

    for sample, prediction in zip(
        samples, predictions
    ):

        input_text = normalize(sample["input"])
        gold = normalize(sample["output"])

        prediction = normalize(prediction.strip())

        valid, status = validate_prediction(
            input_text,
            prediction
        )

        letters_match = (
            normalize(remove_diacritics(prediction))
            ==
            normalize(remove_diacritics(input_text))
        )

        if not letters_match:
            letter_mismatch_count += 1

        if valid:

            scorer_output = prediction

            valid_gold.append(gold)
            valid_predictions.append(prediction)

        else:

            invalid_count += 1

            if status == "empty_output":
                empty_count += 1

            # Explicit fallback policy
            scorer_output = remove_diacritics(input_text)

        exact_match = valid and prediction == gold

        exact_count += int(exact_match)

        gold_lines.append(gold)
        scorer_predictions.append(scorer_output)

        records.append({
            "id": sample["id"],
            "input": input_text,
            "reference": gold,
            "raw_prediction": prediction,
            "scorer_prediction": scorer_output,
            "valid": valid,
            "status": status,
            "base_letters_preserved": letters_match,
            "exact_match": exact_match,
            "fallback_used": not valid,
        })

    gold_path = output_dir / "gold.txt"
    prediction_path = output_dir / "predictions.txt"

    save_lines(gold_path, gold_lines)
    save_lines(prediction_path, scorer_predictions)

    scorer_result = run_official_scorer(
        gold_path,
        prediction_path
    )

    (output_dir / "official_scores.txt").write_text(
        scorer_result,
        encoding="utf-8"
    )

    metrics = parse_scorer_output(scorer_result)

    valid_only_metrics = None

    if valid_predictions:

        valid_gold_path = output_dir / "valid_gold.txt"

        valid_predictions_path = (
            output_dir / "valid_predictions.txt"
        )

        save_lines(valid_gold_path, valid_gold)

        save_lines(
            valid_predictions_path,
            valid_predictions
        )

        valid_result = run_official_scorer(
            valid_gold_path,
            valid_predictions_path
        )

        valid_only_metrics = parse_scorer_output(
            valid_result
        )

    total = len(samples)

    report = {
        "system": system_name,
        "total_samples": total,
        "valid_outputs": total - invalid_count,
        "invalid_outputs": invalid_count,

        "invalid_output_rate":
            invalid_count / total * 100,

        "empty_output_rate":
            empty_count / total * 100,

        "base_letter_mismatch_rate":
            letter_mismatch_count / total * 100,

        "exact_sentence_match":
            exact_count / total * 100,

        "fallback_policy":
            "Use undiacritised input for invalid outputs",

        "all_samples_with_fallback_metrics": metrics,

        "valid_only_metrics": valid_only_metrics,
    }

    with (
        output_dir / "predictions.jsonl"
    ).open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    (output_dir / "metrics.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    return report