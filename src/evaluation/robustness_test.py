
import json
import random
import time
from pathlib import Path

import torch
from tqdm import tqdm

from src.evaluation.final_evaluation import (
    load_system,
    predict_block,
)

from src.evaluation.evaluation_pipeline import (
    evaluate_predictions,
)

from src.evaluation.evaluate_optimized import (
    strip_diacritics,
    normalize,
    INSTRUCTION,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT / "results" / "metrics" / "robustness"
)

SEED = 42

MODEL = "qwen-0.5b"
RUN_NAME = "qwen-0.5b-main-5000"

BATCH_SIZE = 64
CHUNK_TOKENS = 45

SAMPLE_COUNT = 100

MARKS = set(
    "\u064B\u064C\u064D\u064E"
    "\u064F\u0650\u0651\u0652"
)


# ==========================================
# CREATE PARTIALLY DIACRITISED TEXT
# ==========================================

def partial_diacritics(text, ratio, rng):

    text = normalize(text)

    positions = [
        i for i, char in enumerate(text)
        if char in MARKS
    ]

    keep_count = round(
        len(positions) * ratio
    )

    keep = set(
        rng.sample(positions, keep_count)
    )

    return "".join(
        char
        for i, char in enumerate(text)
        if char not in MARKS or i in keep
    )


# ==========================================
# MODERN STANDARD ARABIC DATASET
# ==========================================

MSA_TEXTS = [
    "تَسْتَخْدِمُ الشَّرِكَاتُ الذَّكَاءَ الِاصْطِنَاعِيَّ لِتَحْسِينِ خَدَمَاتِهَا.",
    "أَطْلَقَتِ الْجَامِعَةُ بَرْنَامَجًا جَدِيدًا لِتَدْرِيبِ الطُّلَّابِ.",
    "يَعْمَلُ الْمُهَنْدِسُ عَلَى تَطْوِيرِ تَطْبِيقٍ إِلِكْتُرُونِيٍّ.",
    "تَسْعَى الْحُكُومَةُ إِلَى تَحْصِينِ الشَّبَكَاتِ الرَّقْمِيَّةِ.",
    "يُسَاعِدُ الْإِنْتَرْنِتُ الطُّلَّابَ عَلَى الْوُصُولِ إِلَى الْمَعْلُومَاتِ.",
    "تَرْتَفِعُ دَرَجَاتُ الْحَرَارَةِ خِلَالَ فَصْلِ الصَّيْفِ.",
    "تُسَاهِمُ الطَّاقَةُ الشَّمْسِيَّةُ فِي حِمَايَةِ الْبِيئَةِ.",
    "يَحْتَاجُ الْمَرِيضُ إِلَى الرَّاحَةِ وَالرِّعَايَةِ الصِّحِّيَّةِ.",
    "اشْتَرَى الطَّالِبُ حَاسُوبًا مَحْمُولًا لِإِكْمَالِ مَشْرُوعِهِ.",
    "تَعْتَمِدُ السَّيَّارَاتُ الْكَهْرَبَائِيَّةُ عَلَى الْبَطَّارِيَّاتِ.",
    "نَشَرَ الْبَاحِثُ دِرَاسَةً عَنْ مُعَالَجَةِ اللُّغَةِ الطَّبِيعِيَّةِ.",
    "يُوَفِّرُ التَّعْلِيمُ عَنْ بُعْدٍ فُرَصًا جَدِيدَةً لِلتَّعَلُّمِ.",
    "تُطَوِّرُ الشَّرِكَةُ نِظَامًا آمِنًا لِحِمَايَةِ الْبَيَانَاتِ.",
    "يَقْرَأُ الطَّالِبُ الْأَخْبَارَ عَلَى هَاتِفِهِ الذَّكِيِّ.",
    "انْخَفَضَ اسْتِهْلَاكُ الْكَهْرَبَاءِ فِي الْمَبْنَى.",
    "تَعْمَلُ الْفِرْقَةُ عَلَى إِصْلَاحِ الْمُشْكِلَاتِ التِّقْنِيَّةِ.",
    "يُرْسِلُ الْمُوَظَّفُ التَّقْرِيرَ عَبْرَ الْبَرِيدِ الْإِلِكْتُرُونِيِّ.",
    "تَحْتَفِلُ الْمَدْرَسَةُ بِنَجَاحِ طُلَّابِهَا.",
    "يَسْتَطِيعُ الرُّوبُوتُ تَنْفِيذَ مَهَامَّ مُتَعَدِّدَةٍ.",
    "تَسْتَضِيفُ الْمَدِينَةُ مُؤْتَمَرًا دَوْلِيًّا لِلتِّكْنُولُوجْيَا.",
]


def build_msa_samples():

    return [
        {
            "id": f"msa_{index + 1}",
            "instruction": INSTRUCTION,
            "input": strip_diacritics(text),
            "output": normalize(text),
        }
        for index, text in enumerate(MSA_TEXTS)
    ]


# ==========================================
# LOAD CLASSICAL TEST SAMPLES
# ==========================================

def load_classical_samples():

    path = (
        ROOT
        / "data"
        / "processed"
        / "test.jsonl"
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

    assert len(samples) == 2500

    rng = random.Random(SEED)

    return rng.sample(
        samples,
        SAMPLE_COUNT,
    )


# ==========================================
# RUN ROBUSTNESS EXPERIMENT
# ==========================================

def run_experiment(
    model,
    tokenizer,
    samples,
    name,
):

    print("\n" + "=" * 60)
    print("EXPERIMENT:", name)
    print("Samples:", len(samples))
    print("=" * 60)

    output_path = OUTPUT_DIR / name

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Gold references are never passed
    # to the inference function.

    inference_samples = [
        {"input": row["input"]}
        for row in samples
    ]

    predictions = []

    torch.cuda.synchronize()
    start = time.perf_counter()

    for offset in tqdm(
        range(0, len(samples), 32),
        desc=name,
    ):

        block = inference_samples[
            offset:offset + 32
        ]

        predictions.extend(
            predict_block(
                model,
                tokenizer,
                block,
                BATCH_SIZE,
                CHUNK_TOKENS,
            )
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    report = evaluate_predictions(
        samples,
        predictions,
        output_path,
        name,
    )

    report.update({
        "seed": SEED,
        "model": MODEL,
        "run_name": RUN_NAME,
        "batch_size": BATCH_SIZE,
        "chunk_tokens": CHUNK_TOKENS,
        "inference_seconds": elapsed,
    })

    (output_path / "metrics.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    return report


# ==========================================
# MAIN
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    classical = load_classical_samples()

    rng = random.Random(SEED)

    partially_marked = []

    for sample in classical:

        row = dict(sample)

        row["input"] = partial_diacritics(
            sample["output"],
            0.5,
            rng,
        )

        assert (
            strip_diacritics(row["input"])
            == strip_diacritics(sample["input"])
        )

        partially_marked.append(row)

    msa = build_msa_samples()

    experiments = {
        "classical_unmarked": classical,
        "classical_partial_50": partially_marked,
        "modern_msa": msa,
    }

    model, tokenizer = load_system(
        "fine-tuned",
        MODEL,
        RUN_NAME,
    )

    summary = []

    for name, samples in experiments.items():

        report = run_experiment(
            model,
            tokenizer,
            samples,
            name,
        )

        metrics = report[
            "all_samples_with_fallback_metrics"
        ]

        summary.append({
            "experiment": name,
            "samples": len(samples),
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
                report["inference_seconds"],
        })

    report_path = (
        OUTPUT_DIR / "robustness_summary.json"
    )

    report_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("BONUS 2 - ROBUSTNESS RESULTS")
    print("=" * 60)

    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=4,
    ))

    print("\nResults saved to:", report_path)


if __name__ == "__main__":
    main()
