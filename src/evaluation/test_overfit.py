import json
import time
from pathlib import Path

import torch

from peft import PeftModel
from tqdm import tqdm

from src.inference.model_loader import load_model

from src.evaluation.run_baseline import (
    generate_prediction,
)

from src.evaluation.evaluation_pipeline import (
    evaluate_predictions,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

RUN_NAME = "qwen-0.5b-overfit"

TRAIN_PATH = (
    ROOT_DIR / "data/processed/train_clean.jsonl"
)

TRAIN_REPORT_PATH = (
    ROOT_DIR
    / "results/reports"
    / RUN_NAME
    / "training_report.json"
)

ADAPTER_PATH = (
    ROOT_DIR
    / "checkpoints"
    / RUN_NAME
    / "checkpoint-40"
)


def load_seen_samples():

    report = json.loads(
        TRAIN_REPORT_PATH.read_text(
            encoding="utf-8"
        )
    )

    selected_ids = report[
        "train_data"
    ]["selected_ids"]

    with TRAIN_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        samples = {
            sample["id"]: sample
            for sample in map(json.loads, file)
        }

    return [
        samples[sample_id]
        for sample_id in selected_ids
    ]


def main():

    torch.manual_seed(42)

    samples = load_seen_samples()

    print(f"Seen training samples: {len(samples)}")

    print("Loading base model...")

    model, tokenizer = load_model(
        "qwen-0.5b"
    )

    model = PeftModel.from_pretrained(
        model,
        str(ADAPTER_PATH),
        is_trainable=False,
    )

    model.config.use_cache = True
    model.eval()

    predictions = []

    torch.cuda.synchronize()

    start = time.perf_counter()

    for sample in tqdm(
        samples,
        desc="Testing memorization"
    ):

        prediction = generate_prediction(
            model,
            tokenizer,
            sample
        )

        predictions.append(prediction)

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    output_dir = (
        ROOT_DIR
        / "results/metrics/diagnostics"
        / f"{RUN_NAME}-checkpoint40"
    )

    report = evaluate_predictions(
        samples,
        predictions,
        output_dir,
        RUN_NAME,
    )

    report["split"] = "seen_training_samples"

    report["diagnostic_only"] = True
    report["checkpoint_step"] = 40

    report["inference_time_seconds"] = elapsed

    (output_dir / "metrics.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    for sample, prediction in zip(
        samples, predictions
    ):

        print("\n" + "=" * 60)

        print("ID:", sample["id"])
        print("Input:", sample["input"])
        print("Gold:", sample["output"])
        print("Prediction:", prediction)

    print("\nOVERFITTING TEST RESULTS")

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=4
    ))


if __name__ == "__main__":
    main()