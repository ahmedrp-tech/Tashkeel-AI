import json
import random
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer

from src.preprocessing.arabic_utils import (
    remove_diacritics,
)

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data/processed/train_clean.jsonl"
REPORT_DIR = ROOT_DIR / "results/reports"

SEED = 42
SAMPLE_SIZE = 1000

MODELS = {
    "Qwen/Qwen2.5-0.5B-Instruct":
        "7ae557604adf67be50417f59c2c2f167def9a775",

    "Qwen/Qwen2.5-1.5B-Instruct":
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}


def normalize(text):
    return unicodedata.normalize("NFC", text)


def load_samples():

    with DATA_PATH.open("r", encoding="utf-8") as file:
        samples = [json.loads(line) for line in file]

    return random.Random(SEED).sample(
        samples,
        min(SAMPLE_SIZE, len(samples))
    )


def analyze(model_name, revision, samples):

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision
    )

    exact_matches = 0
    normalized_matches = 0
    base_letter_matches = 0
    normalized_input_roundtrip_matches = 0

    mismatch_examples = []

    for sample in samples:

        original = sample["output"]

        token_ids = tokenizer.encode(
            original,
            add_special_tokens=False
        )

        decoded = tokenizer.decode(
            token_ids,
            clean_up_tokenization_spaces=False
        )

        exact_match = original == decoded

        normalized_match = (
            normalize(original) == normalize(decoded)
        )

        base_match = (
            normalize(remove_diacritics(original))
            ==
            normalize(remove_diacritics(decoded))
        )

        normalized_original = normalize(original)

        normalized_ids = tokenizer.encode(
            normalized_original,
            add_special_tokens=False
        )

        normalized_decoded = tokenizer.decode(
            normalized_ids,
            clean_up_tokenization_spaces=False
        )

        normalized_roundtrip = (
            normalized_original == normalized_decoded
        )

        exact_matches += int(exact_match)
        normalized_matches += int(normalized_match)
        base_letter_matches += int(base_match)

        normalized_input_roundtrip_matches += int(
            normalized_roundtrip
        )

        if not exact_match and len(mismatch_examples) < 5:

            mismatch_examples.append({
                "id": sample["id"],
                "original": original,
                "decoded": decoded,
                "same_after_normalization":
                    normalized_match,
                "base_letters_preserved":
                    base_match,
            })

    total = len(samples)

    return {
        "model": model_name,
        "revision": revision,
        "samples": total,

        "exact_match_percent":
            exact_matches / total * 100,

        "normalized_match_percent":
            normalized_matches / total * 100,

        "base_letter_preservation_percent":
            base_letter_matches / total * 100,

        "normalized_input_roundtrip_percent":
            normalized_input_roundtrip_matches
            / total * 100,

        "remaining_normalized_mismatches":
            total - normalized_matches,

        "mismatch_examples": mismatch_examples,
    }


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    samples = load_samples()
    reports = []

    for model_name, revision in MODELS.items():

        print(f"\nAnalyzing: {model_name}")

        report = analyze(
            model_name,
            revision,
            samples
        )

        reports.append(report)

        for key, value in report.items():

            if key != "mismatch_examples":
                print(f"{key}: {value}")

    report_path = (
        REPORT_DIR / "tokenizer_normalization.json"
    )

    report_path.write_text(
        json.dumps(
            reports,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\nNormalization analysis completed!")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()