import argparse
import json
import random
import time
import unicodedata
from pathlib import Path

import torch

from tqdm import tqdm

from src.inference.model_loader import (
    load_model,
    MODELS,
)

from src.evaluation.evaluation_pipeline import (
    evaluate_predictions,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR / "data/processed/validation.jsonl"
)

OUTPUT_DIR = (
    ROOT_DIR / "results/metrics/baselines"
)

SEED = 42


def load_samples(limit):

    with DATA_PATH.open("r", encoding="utf-8") as file:

        samples = [
            json.loads(line)
            for line in file
        ]

    if limit == 0:
        return samples

    return random.Random(SEED).sample(
        samples,
        min(limit, len(samples))
    )


def generate_prediction(
    model,
    tokenizer,
    sample
):

    input_text = unicodedata.normalize(
        "NFC",
        sample["input"]
    )

    messages = [{
        "role": "user",
        "content": (
            sample["instruction"]
            + "\n"
            + input_text
        ),
    }]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).to("cuda")

    input_tokens = len(
        tokenizer.encode(
            input_text,
            add_special_tokens=False
        )
    )

    max_new_tokens = min(
        4096,
        max(128, input_tokens * 6 + 128)
    )

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[
        0,
        inputs["input_ids"].shape[1]:
    ]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "no-diacritics",
            "qwen-0.5b",
            "qwen-1.5b",
        ],
        default="qwen-0.5b"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=30
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be non-negative")

    torch.manual_seed(SEED)

    samples = load_samples(args.limit)

    print(f"System: {args.model}")
    print(f"Samples: {len(samples)}")
    print("Split: validation")

    predictions = []

    if args.model == "no-diacritics":

        start = time.perf_counter()

        predictions = [
            sample["input"]
            for sample in samples
        ]

    else:

        model, tokenizer = load_model(args.model)

        torch.cuda.synchronize()

        start = time.perf_counter()

        for sample in tqdm(
            samples,
            desc="Generating predictions"
        ):

            prediction = generate_prediction(
                model,
                tokenizer,
                sample
            )

            predictions.append(prediction)

        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    run_dir = (
        OUTPUT_DIR
        / f"{args.model}_validation_{len(samples)}"
    )

    report = evaluate_predictions(
        samples,
        predictions,
        run_dir,
        args.model
    )

    report["split"] = "validation"
    report["seed"] = SEED
    report["inference_time_seconds"] = elapsed
    report["average_inference_seconds"] = (
        elapsed / len(samples)
    )

    report["decoding"] = "greedy"

    report["generation_budget"] = (
        "min(4096, max(128, input_tokens * 6 + 128))"
    )

    if args.model in MODELS:

        report["model_revision"] = (
            MODELS[args.model]["revision"]
        )

        report["quantization"] = "4-bit NF4"

    (run_dir / "metrics.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\nBASELINE RESULTS")

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=4
    ))

    print(f"\nResults saved to: {run_dir}")


if __name__ == "__main__":
    main()