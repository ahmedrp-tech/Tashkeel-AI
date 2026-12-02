import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from transformers import AutoTokenizer
from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data/processed/train_clean.jsonl"

REPORT_DIR = ROOT_DIR / "results/reports"
CHART_DIR = ROOT_DIR / "results/charts"

MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
]

SEED = 42
SAMPLE_SIZE = 1000


def load_samples():

    with DATA_PATH.open("r", encoding="utf-8") as file:
        samples = [json.loads(line) for line in file]

    rng = random.Random(SEED)

    return rng.sample(
        samples,
        min(SAMPLE_SIZE, len(samples))
    )


def analyze_model(model_name, samples):

    print(f"\nAnalyzing: {model_name}")

    revision = HfApi().model_info(model_name).sha

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision
    )

    records = []

    for sample in tqdm(samples):

        input_text = sample["input"]
        output_text = sample["output"]

        input_ids = tokenizer.encode(
            input_text,
            add_special_tokens=False
        )

        output_ids = tokenizer.encode(
            output_text,
            add_special_tokens=False
        )

        decoded_input = tokenizer.decode(
            input_ids,
            clean_up_tokenization_spaces=False
        )

        decoded_output = tokenizer.decode(
            output_ids,
            clean_up_tokenization_spaces=False
        )

        input_count = len(input_ids)
        output_count = len(output_ids)

        increase = (
            (output_count - input_count)
            / max(input_count, 1)
        ) * 100

        records.append({
            "model": model_name,
            "sample_id": sample["id"],
            "input_tokens": input_count,
            "output_tokens": output_count,
            "token_increase_percent": increase,
            "input_roundtrip_ok":
                decoded_input == input_text,
            "output_roundtrip_ok":
                decoded_output == output_text,
        })

    df = pd.DataFrame(records)

    report = {
        "model": model_name,
        "revision": revision,
        "tokenizer_class":
            tokenizer.__class__.__name__,
        "vocabulary_size":
            len(tokenizer),
        "model_max_length":
            tokenizer.model_max_length,
        "samples_analyzed":
            len(samples),
        "average_input_tokens":
            float(df["input_tokens"].mean()),
        "average_output_tokens":
            float(df["output_tokens"].mean()),
        "average_token_increase_percent":
            float(df["token_increase_percent"].mean()),
        "maximum_input_tokens":
            int(df["input_tokens"].max()),
        "maximum_output_tokens":
            int(df["output_tokens"].max()),
        "p95_output_tokens":
            float(np.percentile(
                df["output_tokens"], 95
            )),
        "input_roundtrip_accuracy":
            float(
                df["input_roundtrip_ok"].mean()
                * 100
            ),
        "output_roundtrip_accuracy":
            float(
                df["output_roundtrip_ok"].mean()
                * 100
            ),
    }

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=4
    ))

    return report, df


def create_chart(reports):

    labels = [
        report["model"].split("/")[-1]
        for report in reports
    ]

    inputs = [
        report["average_input_tokens"]
        for report in reports
    ]

    outputs = [
        report["average_output_tokens"]
        for report in reports
    ]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        inputs,
        width,
        label="Without Diacritics",
        color="#60A5FA"
    )

    ax.bar(
        x + width / 2,
        outputs,
        width,
        label="With Diacritics",
        color="#2563EB"
    )

    ax.set_ylabel("Average Token Count")
    ax.set_title("Arabic Diacritics Tokenization Analysis")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        CHART_DIR / "tokenizer_comparison.png",
        dpi=300
    )

    plt.close(fig)


def main():

    REPORT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    CHART_DIR.mkdir(
        parents=True, exist_ok=True
    )

    samples = load_samples()

    all_reports = []
    all_records = []

    for model_name in MODELS:

        report, records = analyze_model(
            model_name,
            samples
        )

        all_reports.append(report)
        all_records.append(records)

    with (
        REPORT_DIR / "tokenizer_analysis.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            all_reports,
            file,
            ensure_ascii=False,
            indent=4
        )

    pd.concat(
        all_records,
        ignore_index=True
    ).to_csv(
        REPORT_DIR / "tokenizer_samples.csv",
        index=False,
        encoding="utf-8-sig"
    )

    create_chart(all_reports)

    print("\nTokenizer Analysis Completed!")


if __name__ == "__main__":
    main()