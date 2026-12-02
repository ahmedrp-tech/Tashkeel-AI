import json
import random
from pathlib import Path
from collections import Counter

from tqdm import tqdm
from transformers import AutoTokenizer

from src.preprocessing.text_chunking import (
    split_sample,
)

from src.training.training_dataset import (
    encode_sample,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR / "data/processed/train_clean.jsonl"
)

REPORT_DIR = ROOT_DIR / "results/reports"

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

REVISION = (
    "7ae557604adf67be50417f59c2c2f167def9a775"
)

MAX_LENGTH = 512
SAMPLE_SIZE = 1000
SEED = 42


def main():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=REVISION,
    )

    with DATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        samples = [
            json.loads(line)
            for line in file
        ]

    samples = random.Random(SEED).sample(
        samples,
        SAMPLE_SIZE
    )

    total_chunks = 0
    split_samples = 0
    failed_samples = 0
    max_chunk_tokens = 0

    chunk_distribution = Counter()

    failures = []

    for sample in tqdm(
        samples,
        desc="Testing chunking"
    ):

        try:

            chunks = split_sample(
                sample,
                tokenizer,
                MAX_LENGTH
            )

            total_chunks += len(chunks)

            chunk_distribution[
                len(chunks)
            ] += 1

            if len(chunks) > 1:
                split_samples += 1

            for chunk in chunks:

                token_count = len(
                    encode_sample(
                        chunk,
                        tokenizer
                    )["input_ids"]
                )

                max_chunk_tokens = max(
                    max_chunk_tokens,
                    token_count
                )

        except (ValueError, AssertionError) as error:

            failed_samples += 1

            failures.append({
                "id": sample["id"],
                "error": str(error),
            })

    report = {
        "model": MODEL_NAME,
        "revision": REVISION,
        "max_length": MAX_LENGTH,
        "seed": SEED,
        "original_samples": len(samples),
        "successfully_processed":
            len(samples) - failed_samples,
        "samples_requiring_split":
            split_samples,
        "total_chunks": total_chunks,
        "failed_samples": failed_samples,
        "max_chunk_tokens": max_chunk_tokens,
        "average_chunks_per_successful_sample":
            total_chunks / max(
                len(samples) - failed_samples,
                1
            ),
        "chunk_distribution":
            dict(chunk_distribution),
        "failures": failures,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR / "chunking_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\nCHUNKING TEST RESULTS")

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=4
    ))

    print(f"\nReport: {report_path}")

    if failed_samples:
        raise RuntimeError(
            "Some samples failed chunking validation"
        )

    print("CHUNKING TEST PASSED!")


if __name__ == "__main__":
    main()