import json
import time
import unicodedata
from pathlib import Path

import torch

from src.inference.model_loader import load_model, MODELS

from src.preprocessing.arabic_utils import (
    validate_base_letters,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT_DIR / "results/reports"

MODEL_KEY = "qwen-0.5b"

INSTRUCTION = (
    "أضف التشكيل الكامل إلى النص العربي التالي "
    "دون تغيير أي حرف أو كلمة، وأعد النص فقط."
)

TEST_SENTENCES = [
    "ذهب الطالب إلى المدرسة",
    "العلم نور والجهل ظلام",
    "رفع الجندي العلم",
    "كتب الطالب الدرس",
    "إن القراءة غذاء العقل والروح",
]


def generate_diacritics(model, tokenizer, text):

    text = unicodedata.normalize("NFC", text)

    messages = [
        {
            "role": "user",
            "content": f"{INSTRUCTION}\n{text}"
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to("cuda")

    torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time

    generated_ids = outputs[
        0, inputs["input_ids"].shape[1]:
    ]

    generated_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    generated_text = unicodedata.normalize(
        "NFC",
        generated_text
    )

    return {
        "input": text,
        "output": generated_text,
        "base_letters_preserved":
            validate_base_letters(
                text,
                generated_text
            ),
        "generated_tokens": len(generated_ids),
        "inference_time_seconds":
            round(elapsed_time, 3),
    }


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.manual_seed(42)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model, tokenizer = load_model(MODEL_KEY)

    results = []

    for text in TEST_SENTENCES:

        result = generate_diacritics(
            model,
            tokenizer,
            text
        )

        results.append(result)

        print("\n" + "=" * 50)
        print("Input:", result["input"])
        print("Output:", result["output"])
        print(
            "Letters Preserved:",
            result["base_letters_preserved"]
        )
        print(
            "Time:",
            result["inference_time_seconds"],
            "seconds"
        )

    report = {
        "model": MODELS[MODEL_KEY]["name"],
        "revision": MODELS[MODEL_KEY]["revision"],
        "quantization": "4-bit NF4",
        "gpu": torch.cuda.get_device_name(0),
        "max_new_tokens": 256,
        "decoding": "greedy",
        "seed": 42,
        "peak_memory_gb": round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            3
        ),
        "results": results,
    }

    report_path = (
        REPORT_DIR / "model_smoke_test.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("MODEL SMOKE TEST COMPLETED")
    print("Peak GPU Memory:", report["peak_memory_gb"], "GB")
    print("Report:", report_path)


if __name__ == "__main__":
    main()