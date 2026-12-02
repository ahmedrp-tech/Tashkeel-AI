import re
import unicodedata

from src.preprocessing.arabic_utils import (
    remove_diacritics,
    validate_base_letters,
)

from src.training.training_dataset import (
    encode_sample,
)


def split_sample(sample, tokenizer, max_length=512):

    gold = unicodedata.normalize(
        "NFC",
        sample["output"]
    )

    original_input = unicodedata.normalize(
        "NFC",
        sample["input"]
    )

    if remove_diacritics(gold) != original_input:
        raise ValueError(
            f"Alignment error: {sample['id']}"
        )

    def create_chunk(text, index):

        return {
            "id": f"{sample['id']}_chunk_{index}",
            "parent_id": sample["id"],
            "instruction": sample["instruction"],
            "input": remove_diacritics(text),
            "output": text,
        }

    full_sample = create_chunk(gold, 1)

    if len(
        encode_sample(
            full_sample, tokenizer
        )["input_ids"]
    ) <= max_length:

        return [full_sample]

    # Preserve words and whitespace exactly
    units = re.findall(
        r"\S+\s*|\s+",
        gold
    )

    chunks = []
    current = ""

    for unit in units:

        candidate = current + unit

        chunk = create_chunk(
            candidate,
            len(chunks) + 1
        )

        token_count = len(
            encode_sample(
                chunk,
                tokenizer
            )["input_ids"]
        )

        if token_count <= max_length:

            current = candidate

        else:

            if current:

                chunks.append(
                    create_chunk(
                        current,
                        len(chunks) + 1
                    )
                )

            current = unit

            single_chunk = create_chunk(
                current,
                len(chunks) + 1
            )

            if len(
                encode_sample(
                    single_chunk,
                    tokenizer
                )["input_ids"]
            ) > max_length:

                raise ValueError(
                    f"Unit exceeds token budget: "
                    f"{sample['id']}"
                )

    if current:

        chunks.append(
            create_chunk(
                current,
                len(chunks) + 1
            )
        )

    reconstructed_gold = "".join(
        chunk["output"]
        for chunk in chunks
    )

    reconstructed_input = "".join(
        chunk["input"]
        for chunk in chunks
    )

    assert reconstructed_gold == gold

    assert reconstructed_input == original_input

    for chunk in chunks:

        assert validate_base_letters(
            chunk["input"],
            chunk["output"]
        )

        assert len(
            encode_sample(
                chunk,
                tokenizer
            )["input_ids"]
        ) <= max_length

    return chunks