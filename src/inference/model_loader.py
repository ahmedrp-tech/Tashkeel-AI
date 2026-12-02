import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


MODELS = {
    "qwen-0.5b": {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
    },

    "qwen-1.5b": {
        "name": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    },
}


def load_model(model_key="qwen-0.5b"):

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available!")

    if model_key not in MODELS:
        raise ValueError(f"Unknown model: {model_key}")

    config = MODELS[model_key]

    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    print(f"Loading model: {config['name']}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute dtype: {compute_dtype}")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config["name"],
        revision=config["revision"],
    )

    model = AutoModelForCausalLM.from_pretrained(
        config["name"],
        revision=config["revision"],
        quantization_config=quantization_config,
        device_map={"": 0},
        dtype=compute_dtype,
    )

    model.eval()

    print("Model loaded successfully!")
    print(
        "Memory allocated:",
        round(torch.cuda.memory_allocated() / 1024**3, 3),
        "GB"
    )

    return model, tokenizer