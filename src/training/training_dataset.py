import json
import random
import unicodedata
from pathlib import Path

from datasets import Dataset


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data/processed"


def normalize(text):
    return unicodedata.normalize("NFC", text)


def encode_sample(sample, tokenizer):

    instruction = sample["instruction"]

    input_text = normalize(sample["input"])
    target_text = normalize(sample["output"])

    messages = [
        {
            "role": "user",
            "content": instruction + "\n" + input_text,
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    full_messages = messages + [
        {
            "role": "assistant",
            "content": target_text,
        }
    ]

    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )

    full_ids = tokenizer.encode(
        full_text,
        add_special_tokens=False,
    )

    if full_ids[:len(prompt_ids)] != prompt_ids:

        raise ValueError(
            f"Prompt token mismatch: {sample['id']}"
        )

    labels = (
        [-100] * len(prompt_ids)
        + full_ids[len(prompt_ids):]
    )

    assert len(full_ids) == len(labels)

    if not any(label != -100 for label in labels):

        raise ValueError(
            f"No response tokens: {sample['id']}"
        )

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def load_training_dataset(
    tokenizer,
    split,
    limit,
    max_length,
    seed=42,
):

    from src.preprocessing.text_chunking import (
        split_sample,
    )

    filenames = {
        "train": "train_clean.jsonl",
        "validation": "validation.jsonl",
    }

    if split not in filenames:
        raise ValueError(
            "Only train and validation are allowed"
        )

    path = DATA_DIR / filenames[split]

    with path.open("r", encoding="utf-8") as file:

        samples = [
            json.loads(line)
            for line in file
        ]

    random.Random(seed).shuffle(samples)

    if limit > 0:
        samples = samples[:limit]

    encoded_samples = []
    selected_ids = []
    split_samples = 0

    for sample in samples:

        chunks = split_sample(
            sample,
            tokenizer,
            max_length,
        )

        if len(chunks) > 1:
            split_samples += 1

        selected_ids.append(sample["id"])

        for chunk in chunks:

            encoded = encode_sample(
                chunk,
                tokenizer
            )

            assert len(
                encoded["input_ids"]
            ) <= max_length

            encoded_samples.append(encoded)

    if not encoded_samples:
        raise ValueError("No training samples")

    report = {
        "split": split,
        "original_samples": len(samples),
        "selected_samples": len(encoded_samples),
        "samples_requiring_split": split_samples,
        "total_chunks": len(encoded_samples),
        "skipped_long_samples": 0,
        "max_length": max_length,
        "seed": seed,
        "selected_ids": selected_ids,
    }

    print(f"\n{split.upper()} DATASET")
    print(f"Original samples: {len(samples)}")
    print(f"Split samples: {split_samples}")
    print(f"Total chunks: {len(encoded_samples)}")
    print(f"Max length: {max_length}")

    return Dataset.from_list(encoded_samples), report