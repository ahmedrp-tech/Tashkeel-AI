
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm

from src.inference.model_loader import load_model


ROOT = Path(__file__).resolve().parents[2]

DIACRITICS = re.compile(r"[\u064B-\u0652]")

INSTRUCTION = (
    "أضف التشكيل الكامل إلى النص العربي التالي "
    "دون تغيير أي حرف أو كلمة، وأعد النص فقط."
)


def normalize(text):
    return unicodedata.normalize("NFC", text)


def strip_diacritics(text):
    return DIACRITICS.sub("", normalize(text))


def token_count(tokenizer, text):
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False
        )
    )


def split_text(text, tokenizer, max_tokens):

    words = text.split()
    chunks = []
    current = []

    for word in words:

        candidate = " ".join(current + [word])

        if (
            current
            and token_count(tokenizer, candidate) > max_tokens
        ):
            chunks.append(" ".join(current))
            current = [word]
        else:
            current.append(word)

    if current:
        chunks.append(" ".join(current))

    return chunks


def build_prompt(tokenizer, text):

    messages = [
        {
            "role": "user",
            "content": INSTRUCTION + "\n" + text,
        }
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.inference_mode()
def generate_batch(model, tokenizer, chunks):

    prompts = [
        build_prompt(tokenizer, chunk)
        for chunk in chunks
    ]

    inputs = tokenizer(
        prompts,
        padding=True,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(model.device)

    prompt_length = inputs["input_ids"].shape[1]

    largest_chunk = max(
        token_count(tokenizer, chunk)
        for chunk in chunks
    )

    budget = min(
        max(64, largest_chunk * 5 + 32),
        max(1, 512 - prompt_length),
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=budget,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
    )

    generated = outputs[:, prompt_length:]

    predictions = tokenizer.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    return [
        normalize(prediction.strip())
        for prediction in predictions
    ]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="qwen-0.5b",
    )

    parser.add_argument(
        "--run-name",
        default="qwen-0.5b-small-500",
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

    args = parser.parse_args()

    if args.batch_size < 1 or args.chunk_tokens < 1:
        parser.error("Batch size and chunk tokens must be positive.")

    previous_path = (
        ROOT
        / "results"
        / "metrics"
        / "fine_tuned"
        / "qwen-0.5b-small-500_validation_30"
        / "predictions.jsonl"
    )

    adapter_path = (
        ROOT
        / "checkpoints"
        / args.run_name
        / "final_adapter"
    )

    output_dir = (
        ROOT
        / "results"
        / "metrics"
        / "optimized"
        / (
            f"{args.run_name}"
            f"_chunk{args.chunk_tokens}"
            f"_batch{args.batch_size}"
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with previous_path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        samples = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not samples:
        raise ValueError("No validation samples found.")

    print("Validation samples:", len(samples))

    model, tokenizer = load_model(args.model)

    model = PeftModel.from_pretrained(
        model,
        str(adapter_path)
    )

    model.eval()
    model.config.use_cache = True

    tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tasks = []
    sample_chunks = {}
    results = {}

    for index, sample in enumerate(samples):

        chunks = split_text(
            normalize(sample["input"]),
            tokenizer,
            args.chunk_tokens,
        )

        sample_chunks[index] = chunks
        results[index] = [""] * len(chunks)

        for chunk_index, chunk in enumerate(chunks):

            tasks.append({
                "sample_index": index,
                "chunk_index": chunk_index,
                "text": chunk,
                "tokens": token_count(tokenizer, chunk),
            })

    # Group similar lengths to reduce padding.
    tasks.sort(key=lambda task: task["tokens"])

    print("Total chunks:", len(tasks))
    print("Batch size:", args.batch_size)
    print("Chunk tokens:", args.chunk_tokens)
    print("KV cache: enabled")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for offset in tqdm(
        range(0, len(tasks), args.batch_size),
        desc="Optimized inference",
    ):

        batch = tasks[
            offset:offset + args.batch_size
        ]

        predictions = generate_batch(
            model,
            tokenizer,
            [
                task["text"]
                for task in batch
            ],
        )

        for task, prediction in zip(
            batch,
            predictions
        ):

            results[
                task["sample_index"]
            ][
                task["chunk_index"]
            ] = prediction

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    valid_count = 0
    exact_count = 0
    valid_chunks = 0
    rows = []

    for index, sample in enumerate(samples):

        input_text = normalize(sample["input"])
        reference = normalize(sample["reference"])

        original_chunks = sample_chunks[index]
        predicted_chunks = results[index]

        prediction = " ".join(predicted_chunks)

        # Restore the original whitespace only when
        # all non-whitespace base characters match.
        if (
            strip_diacritics(prediction).split()
            == strip_diacritics(input_text).split()
        ):
            words = iter(prediction.split())

            prediction = re.sub(
                r"\S+",
                lambda _: next(words),
                input_text,
            )

        is_valid = (
            strip_diacritics(prediction)
            == strip_diacritics(input_text)
        )

        exact = is_valid and prediction == reference

        valid_count += int(is_valid)
        exact_count += int(exact)

        chunk_validity = [
            strip_diacritics(predicted)
            == strip_diacritics(original)
            for original, predicted in zip(
                original_chunks,
                predicted_chunks
            )
        ]

        valid_chunks += sum(chunk_validity)

        rows.append({
            "id": sample["id"],
            "input": input_text,
            "reference": reference,
            "raw_prediction": prediction,
            "valid": is_valid,
            "exact_match": exact,
            "chunk_count": len(original_chunks),
            "chunk_validity": chunk_validity,
            "original_chunks": original_chunks,
            "predicted_chunks": predicted_chunks,
            "previous_prediction": sample["raw_prediction"],
            "previous_valid": sample["valid"],
        })

    total = len(samples)

    previous_valid = sum(
        bool(sample["valid"])
        for sample in samples
    )

    report = {
        "model": args.model,
        "run_name": args.run_name,
        "split": "validation",
        "total_samples": total,
        "total_chunks": len(tasks),
        "batch_size": args.batch_size,
        "max_chunk_tokens": args.chunk_tokens,
        "previous_valid_outputs": previous_valid,
        "valid_outputs": valid_count,
        "invalid_outputs": total - valid_count,
        "valid_output_rate": round(
            100 * valid_count / total, 2
        ),
        "invalid_output_rate": round(
            100 * (total - valid_count) / total, 2
        ),
        "chunk_validity_rate": round(
            100 * valid_chunks / max(1, len(tasks)), 2
        ),
        "exact_sentence_match": round(
            100 * exact_count / total, 2
        ),
        "inference_seconds": round(elapsed, 2),
        "average_seconds_per_sample": round(
            elapsed / total, 3
        ),
        "peak_gpu_memory_gb": round(
            torch.cuda.max_memory_allocated()
            / 1024**3, 3
        ),
        "decoding": "greedy",
        "use_cache": True,
        "fallback_used": False,
        "diagnostic_only": True,
    }

    with (output_dir / "predictions.jsonl").open(
        "w",
        encoding="utf-8",
    ) as file:

        for row in rows:
            file.write(
                json.dumps(
                    row,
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

    print("\n" + "=" * 60)
    print("OPTIMIZED INFERENCE RESULTS")
    print("=" * 60)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        )
    )

    print("\nResults saved to:", output_dir)


if __name__ == "__main__":
    main()
