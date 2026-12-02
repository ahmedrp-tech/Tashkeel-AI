
import argparse
import gc
import hashlib
import json
import random
import re
import time
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm

from src.inference.model_loader import (
    load_model,
    MODELS,
)

from src.evaluation.evaluation_pipeline import (
    evaluate_predictions,
)

from src.evaluation.evaluate_optimized import (
    normalize,
    strip_diacritics,
    split_text,
    token_count,
    generate_batch,
    INSTRUCTION,
)


ROOT = Path(__file__).resolve().parents[2]
SEED = 42
BLOCK_SIZE = 128


# ==========================================
# JSON UTILITIES
# ==========================================

def save_json(path, data):

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    temp.replace(path)


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==========================================
# LOAD OFFICIAL DATASET
# ==========================================

def load_samples(split, limit):

    path = (
        ROOT
        / "data"
        / "processed"
        / f"{split}.jsonl"
    )

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as file:

        samples = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if split == "test":

        if len(samples) != 2500:
            raise ValueError(
                f"Expected 2500 test samples, "
                f"found {len(samples)}"
            )

        if limit != 0:
            raise ValueError(
                "Final test must use the full test split."
            )

    elif limit > 0:

        samples = random.Random(SEED).sample(
            samples,
            min(limit, len(samples)),
        )

    for sample in samples:

        if sample["instruction"].strip() != INSTRUCTION:
            raise ValueError(
                "Dataset instruction differs from "
                "the optimized inference instruction."
            )

    if not samples:
        raise ValueError("Dataset is empty.")

    return samples


# ==========================================
# REASSEMBLE CHUNKS
# ==========================================

def restore_whitespace(input_text, prediction):

    if (
        strip_diacritics(prediction).split()
        == strip_diacritics(input_text).split()
    ):

        words = iter(prediction.split())

        return re.sub(
            r"\S+",
            lambda _: next(words),
            input_text,
        )

    return prediction


# ==========================================
# BATCH INFERENCE
# ==========================================

def predict_block(
    model,
    tokenizer,
    samples,
    batch_size,
    chunk_tokens,
):

    tasks = []
    results = {}

    for sample_index, sample in enumerate(samples):

        input_text = normalize(sample["input"])

        chunks = split_text(
            input_text,
            tokenizer,
            chunk_tokens,
        )

        results[sample_index] = [""] * len(chunks)

        for chunk_index, chunk in enumerate(chunks):

            tasks.append({
                "sample_index": sample_index,
                "chunk_index": chunk_index,
                "text": chunk,
                "tokens": token_count(
                    tokenizer,
                    chunk,
                ),
            })

    tasks.sort(
        key=lambda item: item["tokens"]
    )

    for offset in range(
        0,
        len(tasks),
        batch_size,
    ):

        batch = tasks[
            offset:offset + batch_size
        ]

        predictions = generate_batch(
            model,
            tokenizer,
            [
                item["text"]
                for item in batch
            ],
        )

        if len(predictions) != len(batch):
            raise RuntimeError(
                "Prediction count mismatch."
            )

        for item, prediction in zip(
            batch,
            predictions,
        ):

            results[
                item["sample_index"]
            ][
                item["chunk_index"]
            ] = prediction

    final_predictions = []

    for index, sample in enumerate(samples):

        prediction = " ".join(results[index])

        prediction = restore_whitespace(
            normalize(sample["input"]),
            prediction,
        )

        final_predictions.append(prediction)

    return final_predictions


# ==========================================
# MODEL LOADING
# ==========================================

def load_system(system, model_key, run_name):

    model, tokenizer = load_model(model_key)

    if system == "fine-tuned":

        adapter_path = (
            ROOT
            / "checkpoints"
            / run_name
            / "final_adapter"
        )

        if not adapter_path.exists():
            raise FileNotFoundError(adapter_path)

        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=False,
        )

    model.eval()
    model.config.use_cache = True

    tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None:

        tokenizer.pad_token = (
            tokenizer.eos_token
        )

    return model, tokenizer


# ==========================================
# RESUMABLE SYSTEM EVALUATION
# ==========================================

def evaluate_system(
    system,
    samples,
    args,
    root_output,
):

    output_dir = root_output / system

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 60)
    print("EVALUATING:", system)
    print("=" * 60)

    configuration = {
        "system": system,
        "model": args.model,
        "model_revision": MODELS[
            args.model
        ]["revision"],
        "run_name": args.run_name,
        "split": args.split,
        "samples": len(samples),
        "sample_ids": [
            sample["id"]
            for sample in samples
        ],
        "dataset_sha256": file_hash(
            ROOT
            / "data"
            / "processed"
            / f"{args.split}.jsonl"
        ),
        "batch_size": args.batch_size,
        "chunk_tokens": args.chunk_tokens,
        "block_size": BLOCK_SIZE,
        "inference_code_sha256": file_hash(
            ROOT
            / "src"
            / "evaluation"
            / "evaluate_optimized.py"
        ),
        "evaluation_code_sha256": file_hash(
            Path(__file__).resolve()
        ),
        "seed": SEED,
    }

    if system == "fine-tuned":

        adapter_path = (
            ROOT
            / "checkpoints"
            / args.run_name
            / "final_adapter"
        )

        configuration["adapter_hashes"] = {
            path.name: file_hash(path)
            for path in sorted(
                adapter_path.glob("adapter_*")
            )
            if path.is_file()
        }

    config_path = output_dir / "configuration.json"

    if config_path.exists():

        if load_json(config_path) != configuration:

            raise RuntimeError(
                "Evaluation configuration changed. "
                "Use a different --tag to start "
                "a new experiment."
            )

    else:

        save_json(
            config_path,
            configuration,
        )

    blocks_dir = output_dir / "progress"

    blocks_dir.mkdir(exist_ok=True)

    predictions = []
    inference_seconds = 0.0
    model = None
    tokenizer = None
    peak_memory = 0.0

    try:

        for start in tqdm(
            range(
                0,
                len(samples),
                BLOCK_SIZE,
            ),
            desc=system,
        ):

            block = samples[
                start:start + BLOCK_SIZE
            ]

            block_path = (
                blocks_dir
                / f"block_{start:06d}.json"
            )

            if block_path.exists():

                saved = load_json(block_path)

                expected_ids = [
                    row["id"]
                    for row in block
                ]

                if saved["ids"] != expected_ids:

                    raise RuntimeError(
                        "Saved block IDs do not match."
                    )

                if len(saved["predictions"]) != len(block):

                    raise RuntimeError(
                        "Invalid saved block."
                    )

            else:

                if (
                    system != "no-diacritics"
                    and model is None
                ):

                    model, tokenizer = load_system(
                        system,
                        args.model,
                        args.run_name,
                    )

                    torch.cuda.reset_peak_memory_stats()

                if system != "no-diacritics":
                    torch.cuda.synchronize()

                start_time = time.perf_counter()

                if system == "no-diacritics":

                    block_predictions = [
                        sample["input"]
                        for sample in block
                    ]

                else:

                    block_predictions = predict_block(
                        model,
                        tokenizer,
                        block,
                        args.batch_size,
                        args.chunk_tokens,
                    )

                    torch.cuda.synchronize()

                    peak_memory = max(
                        peak_memory,
                        torch.cuda.max_memory_allocated()
                        / 1024**3,
                    )

                elapsed = (
                    time.perf_counter()
                    - start_time
                )

                saved = {
                    "ids": [
                        sample["id"]
                        for sample in block
                    ],
                    "predictions": block_predictions,
                    "inference_seconds": elapsed,
                    "peak_gpu_memory_gb": peak_memory,
                }

                save_json(
                    block_path,
                    saved,
                )

            predictions.extend(
                saved["predictions"]
            )

            inference_seconds += saved[
                "inference_seconds"
            ]

            peak_memory = max(
                peak_memory,
                saved.get(
                    "peak_gpu_memory_gb",
                    0.0,
                ),
            )

    finally:

        del model
        del tokenizer

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Existing official evaluation pipeline.
    report = evaluate_predictions(
        samples,
        predictions,
        output_dir,
        system,
    )

    report.update({
        "model": args.model,
        "model_revision": MODELS[
            args.model
        ]["revision"],
        "split": args.split,
        "seed": SEED,
        "batch_size": args.batch_size,
        "chunk_tokens": args.chunk_tokens,
        "decoding": (
            "greedy"
            if system != "no-diacritics"
            else "not applicable"
        ),
        "quantization": (
            "4-bit NF4"
            if system != "no-diacritics"
            else "not applicable"
        ),
        "inference_time_seconds":
            inference_seconds,
        "average_inference_seconds":
            inference_seconds / len(samples),
        "peak_gpu_memory_gb":
            round(peak_memory, 3),
    })

    save_json(
        output_dir / "metrics.json",
        report,
    )

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=4,
    ))

    return report


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=list(MODELS),
        default="qwen-0.5b",
    )

    parser.add_argument(
        "--run-name",
        default="qwen-0.5b-main-5000",
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=45,
    )

    parser.add_argument(
        "--system",
        choices=[
            "all",
            "no-diacritics",
            "zero-shot",
            "fine-tuned",
        ],
        default="all",
    )

    parser.add_argument(
        "--tag",
        default="v1",
    )

    args = parser.parse_args()

    if (
        args.limit < 0
        or args.batch_size < 1
        or args.chunk_tokens < 1
    ):
        parser.error("Invalid numeric arguments.")

    samples = load_samples(
        args.split,
        args.limit,
    )

    output_dir = (
        ROOT
        / "results"
        / "metrics"
        / "final"
        / (
            f"{args.run_name}_{args.split}"
            f"_{len(samples)}_{args.tag}"
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    systems = [
        "no-diacritics",
        "zero-shot",
        "fine-tuned",
    ]

    selected = (
        systems
        if args.system == "all"
        else [args.system]
    )

    print("\n" + "=" * 60)
    print("TASHKEEL AI - FINAL EVALUATION")
    print("=" * 60)

    print("Split:", args.split)
    print("Samples:", len(samples))
    print("Batch size:", args.batch_size)
    print("Chunk tokens:", args.chunk_tokens)
    print("Resume: enabled")

    for system in selected:

        evaluate_system(
            system,
            samples,
            args,
            output_dir,
        )

    summary = []

    for system in systems:

        metrics_path = (
            output_dir
            / system
            / "metrics.json"
        )

        if not metrics_path.exists():
            continue

        report = load_json(metrics_path)

        metrics = report[
            "all_samples_with_fallback_metrics"
        ]

        summary.append({
            "system": system,
            "samples": report["total_samples"],
            "DER_with_CE":
                metrics["DER"]["with_case_endings"],
            "DER_without_CE":
                metrics["DER"]["without_case_endings"],
            "WER_with_CE":
                metrics["WER"]["with_case_endings"],
            "WER_without_CE":
                metrics["WER"]["without_case_endings"],
            "invalid_rate":
                report["invalid_output_rate"],
            "exact_match":
                report["exact_sentence_match"],
            "inference_seconds":
                report["inference_time_seconds"],
        })

    save_json(
        output_dir / "comparison.json",
        summary,
    )

    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)

    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=4,
    ))

    print("\nResults saved to:", output_dir)


if __name__ == "__main__":
    main()
