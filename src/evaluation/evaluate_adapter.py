import argparse
import json
import time
from pathlib import Path

import torch

from peft import PeftModel
from tqdm import tqdm

from src.inference.model_loader import (
    load_model,
    MODELS,
)

from src.evaluation.run_baseline import (
    load_samples,
    generate_prediction,
)

from src.evaluation.evaluation_pipeline import (
    evaluate_predictions,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

SEED = 42


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=list(MODELS),
        default="qwen-0.5b",
    )

    parser.add_argument(
        "--run-name",
        default="qwen-0.5b-pilot",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=30,
    )

    args = parser.parse_args()

    torch.manual_seed(SEED)

    adapter_path = (
        ROOT_DIR
        / "checkpoints"
        / args.run_name
        / "final_adapter"
    )

    if not adapter_path.exists():
        raise FileNotFoundError(adapter_path)

    print("Loading trained adapter:")
    print(adapter_path)

    model, tokenizer = load_model(args.model)

    model = PeftModel.from_pretrained(
        model,
        str(adapter_path),
        is_trainable=False,
    )

    model.config.use_cache = True
    model.eval()

    print("Adapter loaded successfully!")

    samples = load_samples(args.limit)

    predictions = []

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for sample in tqdm(
        samples,
        desc="Evaluating fine-tuned model"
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
        / "results"
        / "metrics"
        / "fine_tuned"
        / f"{args.run_name}_validation_{len(samples)}"
    )

    report = evaluate_predictions(
        samples,
        predictions,
        output_dir,
        args.run_name
    )

    report.update({
        "base_model": MODELS[args.model]["name"],
        "model_revision":
            MODELS[args.model]["revision"],

        "adapter_path": str(adapter_path),

        "training_method": "SFT + QLoRA",
        "quantization": "4-bit NF4",

        "split": "validation",
        "seed": SEED,
        "decoding": "greedy",

        "generation_budget":
            "min(4096, max(128, input_tokens * 6 + 128))",

        "inference_time_seconds": elapsed,

        "average_inference_seconds":
            elapsed / len(samples),

        "peak_gpu_memory_gb": round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            3
        ),
    })

    (output_dir / "metrics.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("FINE-TUNED MODEL RESULTS")
    print("=" * 60)

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=4
    ))

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()