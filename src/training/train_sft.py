
import argparse
import json
import math
import time
import inspect
import platform
from pathlib import Path
from importlib.metadata import version

import torch

from transformers import (
    Trainer,
    TrainingArguments,
    set_seed,
)

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)

from src.inference.model_loader import (
    load_model,
    MODELS,
)

from src.training.training_dataset import (
    load_training_dataset,
)


# =====================================================
# PROJECT SETTINGS
# =====================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

SEED = 42
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.05


# =====================================================
# RESPONSE-ONLY DATA COLLATOR
# =====================================================

class ResponseDataCollator:

    def __init__(self, tokenizer):

        self.pad_token_id = tokenizer.pad_token_id

        if self.pad_token_id is None:
            self.pad_token_id = tokenizer.eos_token_id

    def __call__(self, features):

        max_length = max(
            len(feature["input_ids"])
            for feature in features
        )

        batch = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
        }

        for feature in features:

            padding = (
                max_length
                - len(feature["input_ids"])
            )

            batch["input_ids"].append(
                feature["input_ids"]
                + [self.pad_token_id] * padding
            )

            batch["attention_mask"].append(
                feature["attention_mask"]
                + [0] * padding
            )

            batch["labels"].append(
                feature["labels"]
                + [-100] * padding
            )

        return {
            key: torch.tensor(
                value,
                dtype=torch.long,
            )
            for key, value in batch.items()
        }


# =====================================================
# QLORA MODEL PREPARATION
# =====================================================

def prepare_qlora_model(model):

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,

        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],

        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    model.train()

    model.print_trainable_parameters()

    return model


# =====================================================
# TRAINING STEPS CALCULATION
# =====================================================

def calculate_training_steps(
    dataset_size,
    epochs,
    max_steps,
):

    batches_per_epoch = math.ceil(
        dataset_size / BATCH_SIZE
    )

    steps_per_epoch = math.ceil(
        batches_per_epoch
        / GRADIENT_ACCUMULATION
    )

    if max_steps > 0:

        total_steps = max_steps

    else:

        total_steps = math.ceil(
            steps_per_epoch * epochs
        )

    warmup_steps = max(
        1,
        round(total_steps * WARMUP_RATIO)
    )

    return total_steps, warmup_steps


# =====================================================
# LIBRARY VERSIONS
# =====================================================

def get_library_versions():

    libraries = [
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "datasets",
        "bitsandbytes",
        "trl",
        "numpy",
    ]

    versions = {}

    for library in libraries:

        try:
            versions[library] = version(library)

        except Exception:
            versions[library] = "unknown"

    return versions


# =====================================================
# COMPATIBLE TRAINING ARGUMENTS
# =====================================================

def create_training_arguments(
    args,
    run_dir,
    use_bf16,
    warmup_steps,
    eval_steps,
):

    settings = {
        # Output
        "output_dir": str(run_dir),

        # Training duration
        "max_steps": args.max_steps,
        "num_train_epochs": args.epochs,

        # Batch configuration
        "per_device_train_batch_size": BATCH_SIZE,
        "per_device_eval_batch_size": 1,

        "gradient_accumulation_steps":
            GRADIENT_ACCUMULATION,

        # Learning configuration
        "learning_rate": LEARNING_RATE,
        "warmup_steps": warmup_steps,
        "weight_decay": 0.01,
        "lr_scheduler_type": "linear",

        # Mixed precision
        "bf16": use_bf16,
        "fp16": not use_bf16,

        # Optimizer
        "optim": "adamw_torch",
        "max_grad_norm": 1.0,

        # Logging
        "logging_steps": 10,
        "logging_first_step": True,

        # Evaluation
        "eval_strategy": "steps",
        "eval_steps": eval_steps,

        # Checkpoints
        "save_strategy": "steps",
        "save_steps": eval_steps,
        "save_total_limit": 3,

        # Best checkpoint selection
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,

        # Evaluation memory optimization
        "prediction_loss_only": True,

        # Windows compatibility
        "dataloader_num_workers": 0,

        # Disable external integrations
        "report_to": "none",

        # Reproducibility
        "seed": SEED,
        "data_seed": SEED,
    }

    supported = inspect.signature(
        TrainingArguments.__init__
    ).parameters

    # Support different Transformers versions
    if "activation_checkpointing" in supported:

        settings["activation_checkpointing"] = True

    elif "gradient_checkpointing" in supported:

        settings["gradient_checkpointing"] = True

    else:

        raise RuntimeError(
            "Gradient checkpointing is not supported "
            "by this Transformers version."
        )

    # Compatibility with older evaluation argument
    if "eval_strategy" not in supported:

        if "evaluation_strategy" in supported:

            settings["evaluation_strategy"] = (
                settings.pop("eval_strategy")
            )

    # Detect incompatible settings before training
    unsupported = [
        key
        for key in settings
        if key not in supported
    ]

    if unsupported:

        raise RuntimeError(
            "Unsupported TrainingArguments: "
            + ", ".join(unsupported)
        )

    return TrainingArguments(**settings)


# =====================================================
# MAIN TRAINING FUNCTION
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description="Tashkeel AI - SFT + QLoRA Training"
    )

    parser.add_argument(
        "--model",
        choices=list(MODELS),
        default="qwen-0.5b",
    )

    parser.add_argument(
        "--train-limit",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--val-limit",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
    )

    parser.add_argument(
        "--epochs",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--eval-steps",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--run-name",
        default="qwen-0.5b-small-500",
    )

    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    # =================================================
    # VALIDATE ARGUMENTS
    # =================================================

    if args.train_limit < 0 or args.val_limit < 0:

        parser.error(
            "Dataset limits must be non-negative"
        )

    if args.max_length < 64:

        parser.error(
            "Maximum length must be at least 64"
        )

    if args.epochs <= 0:

        parser.error(
            "Epochs must be positive"
        )

    if args.eval_steps <= 0:

        parser.error(
            "Evaluation steps must be positive"
        )

    if args.max_steps != -1 and args.max_steps <= 0:

        parser.error(
            "Maximum steps must be -1 or positive"
        )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is not available!"
        )

    # =================================================
    # REPRODUCIBILITY
    # =================================================

    set_seed(SEED)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    library_versions = get_library_versions()

    print("\nLIBRARY VERSIONS")

    for name, library_version in library_versions.items():

        print(f"{name}: {library_version}")

    # =================================================
    # OUTPUT DIRECTORIES
    # =================================================

    run_dir = (
        ROOT_DIR
        / "checkpoints"
        / args.run_name
    )

    report_dir = (
        ROOT_DIR
        / "results"
        / "reports"
        / args.run_name
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.resume_from_checkpoint:

        resume_path = Path(
            args.resume_from_checkpoint
        )

        if not resume_path.is_dir():

            raise FileNotFoundError(
                f"Checkpoint not found: {resume_path}"
            )

    # =================================================
    # LOAD BASE MODEL
    # =================================================

    model, tokenizer = load_model(
        args.model
    )

    model = prepare_qlora_model(model)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    # =================================================
    # PREPARE TRAINING DATA
    # =================================================

    train_dataset, train_report = (
        load_training_dataset(
            tokenizer,
            split="train",
            limit=args.train_limit,
            max_length=args.max_length,
            seed=SEED,
        )
    )

    validation_dataset, validation_report = (
        load_training_dataset(
            tokenizer,
            split="validation",
            limit=args.val_limit,
            max_length=args.max_length,
            seed=SEED,
        )
    )

    if len(train_dataset) == 0:

        raise RuntimeError(
            "Training dataset is empty!"
        )

    if len(validation_dataset) == 0:

        raise RuntimeError(
            "Validation dataset is empty!"
        )

    # =================================================
    # CALCULATE TRAINING CONFIGURATION
    # =================================================

    total_steps, warmup_steps = (
        calculate_training_steps(
            dataset_size=len(train_dataset),
            epochs=args.epochs,
            max_steps=args.max_steps,
        )
    )

    eval_steps = min(
        args.eval_steps,
        total_steps,
    )

    use_bf16 = torch.cuda.is_bf16_supported()

    data_collator = ResponseDataCollator(
        tokenizer
    )

    training_args = create_training_arguments(
        args=args,
        run_dir=run_dir,
        use_bf16=use_bf16,
        warmup_steps=warmup_steps,
        eval_steps=eval_steps,
    )

    # =================================================
    # INITIALIZE TRAINER
    # =================================================

    trainer = Trainer(
        model=model,
        args=training_args,

        train_dataset=train_dataset,
        eval_dataset=validation_dataset,

        data_collator=data_collator,
    )

    # =================================================
    # DISPLAY CONFIGURATION
    # =================================================

    print("\n" + "=" * 60)
    print("TASHKEEL AI - SFT + QLORA TRAINING")
    print("=" * 60)

    print(f"Model: {MODELS[args.model]['name']}")
    print(f"Run name: {args.run_name}")

    print(f"Training chunks: {len(train_dataset)}")
    print(f"Validation chunks: {len(validation_dataset)}")

    print(f"Epochs: {args.epochs}")
    print(f"Expected optimizer steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print(f"Evaluation interval: {eval_steps}")
    print(f"Maximum sequence length: {args.max_length}")

    print(f"Batch size: {BATCH_SIZE}")
    print(f"Gradient accumulation: {GRADIENT_ACCUMULATION}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"BF16 enabled: {use_bf16}")

    print("TrainingArguments compatibility: PASSED")

    # =================================================
    # START TRAINING
    # =================================================

    torch.cuda.synchronize()

    start = time.perf_counter()

    train_result = trainer.train(
        resume_from_checkpoint=args.resume_from_checkpoint
    )

    torch.cuda.synchronize()

    training_elapsed = (
        time.perf_counter() - start
    )

    # =================================================
    # FINAL VALIDATION
    # =================================================

    validation_result = trainer.evaluate()

    torch.cuda.synchronize()

    total_elapsed = (
        time.perf_counter() - start
    )

    # =================================================
    # SAVE BEST ADAPTER
    # =================================================

    adapter_path = (
        run_dir / "final_adapter"
    )

    trainer.save_model(
        str(adapter_path)
    )

    tokenizer.save_pretrained(
        str(adapter_path)
    )

    trainer.save_state()

    # =================================================
    # BUILD TRAINING REPORT
    # =================================================

    report = {
        "run_name": args.run_name,

        "model": MODELS[args.model]["name"],
        "revision": MODELS[args.model]["revision"],

        "architecture": "Decoder-Only",
        "training_method": "SFT + QLoRA",
        "quantization": "4-bit NF4",

        "loss_type": "Response-only causal LM loss",

        "python_version": platform.python_version(),
        "operating_system": platform.platform(),

        "library_versions": library_versions,

        "gpu": torch.cuda.get_device_name(0),

        "gpu_total_memory_gib": round(
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3,
            3,
        ),

        "compute_dtype": (
            "bfloat16" if use_bf16 else "float16"
        ),

        "trainable_parameters": trainable_parameters,

        "training_seconds": training_elapsed,

        "total_training_and_evaluation_seconds":
            total_elapsed,

        "peak_gpu_memory_gb": round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            3,
        ),

        "expected_optimizer_steps": total_steps,

        "actual_optimizer_steps":
            trainer.state.global_step,

        "warmup_steps": warmup_steps,

        "train_data": train_report,

        "validation_data": validation_report,

        "train_metrics": train_result.metrics,

        "validation_metrics": validation_result,

        "best_checkpoint":
            trainer.state.best_model_checkpoint,

        "best_validation_loss":
            trainer.state.best_metric,

        "completed_epochs":
            trainer.state.epoch,

        "training_arguments":
            training_args.to_dict(),

        "log_history":
            trainer.state.log_history,

        "adapter_path":
            str(adapter_path),

        "seed": SEED,

        "resume_from_checkpoint":
            args.resume_from_checkpoint,
    }

    # =================================================
    # SAVE TRAINING REPORT
    # =================================================

    report_path = (
        report_dir / "training_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
            default=str,
        ),
        encoding="utf-8",
    )

    # =================================================
    # PRINT FINAL RESULTS
    # =================================================

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("Training Metrics:", train_result.metrics)

    print("Validation Metrics:", validation_result)

    print(
        "Training Time:",
        round(training_elapsed, 2),
        "seconds",
    )

    print(
        "Peak GPU Memory:",
        report["peak_gpu_memory_gb"],
        "GB",
    )

    print(
        "Best Checkpoint:",
        report["best_checkpoint"],
    )

    print(
        "Best Validation Loss:",
        report["best_validation_loss"],
    )

    print(
        "Completed Epochs:",
        report["completed_epochs"],
    )

    print("Adapter saved:", adapter_path)

    print("Report saved:", report_path)


if __name__ == "__main__":
    main()
