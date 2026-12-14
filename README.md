# Tashkeel AI | Arabic Text Diacritisation

**Advanced NLP/ML course project (decoder-only language models)**  
A local Arabic diacritisation research workspace based on Qwen2.5-0.5B-Instruct, adapted with response-only SFT and QLoRA.

## Overview

Given an Arabic line without diacritics, the task is to restore its short vowels, shadda, sukun and tanween without changing any base character.

Example (illustrative, not a measured prediction):
- Input: ذهب الطالب إلى المدرسة
- Desired output: ذَهَبَ الطَّالِبُ إِلَى الْمَدْرَسَةِ

The system includes data preparation, decoder-only model adaptation, official evaluation, two bonus experiments and a local FastAPI dashboard. The model is not guaranteed to preserve text or predict every mark correctly.

## Try the model in Google Colab

[Open the demo in Colab](https://colab.research.google.com/github/ahmedrp-tech/Tashkeel-AI/blob/main/notebooks/colab_demo.ipynb) and select a GPU runtime under **Runtime → Change runtime type**. Run the cells in order and edit the Arabic sentence in the last cell.

The notebook downloads Qwen and the trained adapter into the Colab session. It runs inference on Colab's GPU and requires no local NVIDIA GPU, training, or dataset setup.

## Quick start (Windows PowerShell)

Install 64-bit Python 3.13 and use an NVIDIA GPU with a driver compatible with the CUDA 12.8 PyTorch build. Internet access is needed to install the dependencies and download the adapter and base model.

```powershell
git clone https://github.com/ahmedrp-tech/Tashkeel-AI.git
cd Tashkeel-AI
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

The setup creates `.venv`, installs the CUDA build of PyTorch and the application dependencies, and downloads the trained adapter from the [GitHub release](https://github.com/ahmedrp-tech/Tashkeel-AI/releases/tag/v0.1.0). Running the application requires no training or dataset preparation.

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and try `ذهب الطالب إلى المدرسة` in the playground. The first request downloads the pinned Qwen2.5-0.5B-Instruct base model from Hugging Face if it is not cached. Inference runs locally. Stop the server with Ctrl+C.

After setup, start the app with `.\.venv\Scripts\python.exe -m tashkeel_web.server`. Pass `-SkipLaunch` to set up the environment and adapter without starting the server.

For manual adapter installation, extract `final_adapter.zip` into `checkpoints/qwen-0.5b-main-5000/final_adapter/`. That directory should contain `adapter_config.json` and `adapter_model.safetensors`.

### Research files

`requirements-runtime.txt` covers the web app and inference. `requirements.txt` records the original research environment. Raw and processed datasets and intermediate checkpoints are kept outside the repository. They are needed only for the relevant research workflows below.

## Repository layout

```text
Tashkeel-AI/
  data/raw/tashkeela/           # original benchmark repository (not included)
  data/processed/              # train, train_clean, validation, test JSONL (not included)
  src/preprocessing/           # preparation, validation and chunking
  src/tokenizer_analysis/      # tokenizer and normalization experiments
  src/inference/              # model loading and smoke tests
  src/training/               # response-only SFT and QLoRA
  src/evaluation/             # baseline, official scoring, final and robustness
  src/error_analysis/         # diacritic breakdown
  checkpoints/                # final adapter installed by setup.ps1
  results/reports/            # data and training reports
  results/metrics/            # official predictions and metrics
  results/error_analysis/     # per-mark breakdown
  tashkeel_web/               # FastAPI + HTML/CSS/JS frontend
  tests/                      # unit tests
  docs/                       # final report and presentation
```

## Data and compliance

The cleaned Tashkeela benchmark of Fadel et al. (2019), as specified in the course brief, is predominantly classical Arabic. Benchmark repository revision: `e083579c03e489936200b69d792fd426bb576743`. The brief identifies the benchmark code and splits as MIT-licensed; retain the original license and source attribution.

| Split | Official size | After cleaning | Used for main training/evaluation |
|---|---:|---:|---:|
| Train | 50,000 | 49,993 | 5,000 |
| Validation | 2,500 | 2,500 | 250 |
| Test | 2,500 | 2,500 | 2,500 |

Removed six duplicate training inputs and one exact training/validation overlap; no exact train/test or validation/test overlap was reported. Test data was held out for reporting. This is exact-input checking, not proof of absence of near-duplicates or pretraining contamination. Training/validation subsets were chosen for hardware feasibility.

Input fields: id, instruction, input (stripped text), output (gold). Standard Arabic marks U+064B–U+0652 are removed; hamza and punctuation remain. NFC normalization handles equivalent mark ordering. Seven Arabic utility tests passed. Training chunks align input with gold on word boundaries within 512 tokens. Inference splits only the input (45-token target); test gold is not used to choose the chunks.

## Model and training

- Model: Qwen/Qwen2.5-0.5B-Instruct
- Revision: `7ae557604adf67be50417f59c2c2f167def9a775`
- Decoder-only causal language model, 4-bit NF4, BF16 compute.
- Loss only on response tokens; prompt and padding labels use -100.
- LoRA rank 16, alpha 32, dropout 0.05; q/k/v/o and gate/up/down projections.
- Trainable parameters: 8,798,208 of 502,830,976 (1.7497%).
- Seed 42, 2 epochs, max sequence length 512, batch size 1, accumulation 4, LR 2e-4, AdamW Torch, weight decay 0.01.
- Main run: 5,000 original lines, 7,236 chunks; validation 250 lines, 347 chunks; 3,618 optimizer steps; warmup 181 steps; eval every 500 steps.
- Peak allocated GPU memory 1.995 GB, training time 10,585.63 s (~2 h 56 min), best checkpoint 3618, eval loss 0.059969.
- Reproducibility environment recorded: Windows, Python 3.13.3, RTX 3050 Laptop GPU 6 GB, torch 2.11.0+cu128, transformers 5.24.1, PEFT 0.22.0, accelerate 1.16.0, datasets 5.2.0, bitsandbytes 0.50.2, TRL 1.19.0, numpy 2.5.5. These are observed run versions, not universal compatibility recommendations.

Tokenizer analysis (1,000 samples): both Qwen tokenizers had 100% normalized roundtrip and 100% base-letter preservation; exact marked roundtrip 11.3% before NFC comparison; average input 89.04 tokens, marked output 300.277 tokens. This motivated normalization and chunking.

## Reproduce the experiments (optional, time-consuming)

Run these after rebuilding `data/processed/`. Do not overwrite an existing final adapter unless you mean to retrain.

```powershell
python -m pytest tests/test_arabic_utils.py -v
python -m src.preprocessing.validate_dataset
python -m src.tokenizer_analysis.analyze_tokenizer
python -m src.tokenizer_analysis.check_normalization
python -m src.training.train_sft --model qwen-0.5b --train-limit 5000 --val-limit 250 --max-length 512 --max-steps -1 --epochs 2 --eval-steps 500 --run-name qwen-0.5b-main-5000
python -m src.evaluation.final_evaluation --split test --limit 0 --batch-size 64 --chunk-tokens 45 --system all
python -m src.error_analysis.diacritic_breakdown
python -m src.evaluation.robustness_test
```

The original dataset validation script may report the raw overlap; the separate cleaning report records the resolved exact overlaps. The final evaluator uses BLOCK_SIZE=128, greedily decodes with KV cache, left padding, 45-token input chunks and generation budget `min(max(64, largest_chunk*5+32), max(1,512-prompt_length))`. It preserves original whitespace when non-whitespace tokens match. Both Qwen systems use identical generation settings. Saved progress supports resume using the same configuration and tag. No-diacritics baseline returns original input without a model.

## Official test results (2,500 lines)

Percentages; lower DER/WER/SER is better. Primary scores count no-diacritic positions and use unmarked-input fallback for invalid outputs.

| System | DER +CE | DER -CE | WER +CE | WER -CE | Invalid | Exact |
|---|---:|---:|---:|---:|---:|---:|
| No diacritics | 82.19 | 83.28 | 99.52 | 98.89 | 0.00 | 0.00 |
| Zero-shot | 82.19 | 83.28 | 99.52 | 98.89 | 99.60 | 0.00 |
| Fine-tuned | 40.67 | 40.97 | 52.93 | 50.22 | 26.04 | 13.32 |

Fine-tuned: 1,849 valid (73.96%), 651 invalid, 333 exact normalized sentence matches. The all-sample DER decreased by 41.52 percentage points (50.52% relative) versus the no-diacritics baseline. The valid-only subset gives DER 5.04/4.45 and WER 13.29/8.78 (+/- CE); these are conditional scores, not overall accuracy.

Fine-tuned SER: 86.68/81.00; DER excluding no-diacritic positions: 49.31/49.06; WER excluding no-diacritic positions: 52.73/50.09. Official scorer output files contain all variants for all systems. Inference: zero-shot 1,430.89 s; fine-tuned 2,816.34 s.

An invalid output is empty, multiline, or fails the NFC-normalized base-character equality check. The scorer receives unmarked input for invalid outputs; raw predictions remain in predictions.jsonl. Fallback explains why zero-shot and unmarked scores match at reported precision.

## Bonus 1: per-diacritic error breakdown

| Mark | F1 all (%) | F1 valid only (%) |
|---|---:|---:|
| Fatha | 66.95 | 95.74 |
| Damma | 62.83 | 89.26 |
| Kasra | 65.43 | 94.26 |
| Sukun | 68.38 | 97.17 |
| Shadda | 66.10 | 94.89 |
| Fathatan | 63.85 | 90.18 |
| Dammatan | 55.72 | 77.39 |
| Kasratan | 60.51 | 86.09 |

At aligned Arabic letter positions, each mark has TP, FP, FN, precision, recall and F1. Multiple marks can coexist on a letter. All-sample results include fallback. Sukun has highest F1; dammatan lowest. Frequency/syntax are hypotheses, not proven causes.

## Bonus 2: robustness

| Condition | Lines | DER +CE | DER -CE | WER +CE | WER -CE | Invalid | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical unmarked | 100 | 40.25 | 40.58 | 52.65 | 49.78 | 23 | 14 |
| Classical partial 50% | 100 | 62.10 | 63.01 | 77.83 | 76.02 | 47 | 3 |
| Modern MSA | 20 | 58.51 | 57.30 | 83.76 | 81.20 | 75 | 0 |

The paired classical subset uses seed 42 and retains approximately half the gold marks on the partial input. Modern MSA uses 20 authored sentences, an exploratory set requiring human reference review; it is not a published benchmark. These results suggest limited robustness, and do not establish a causal domain effect.

## Dashboard

Overview, text playground, dataset, training, model/tokenizer, official benchmark, error analysis, robustness and about pages. Text runs locally through the saved adapter. The UI defaults to stripping existing marks; a checkbox allows partial input as an experimental mode. Raw output and validity are reported. On invalid lines, the updated web post-processing transfers marks only from matching words and preserves original base characters; unmatched words retain their input. This can produce partially marked output. **This UI-only recovery is not included in the reported benchmark and has not been independently benchmarked.**

## Evidence paths

- `results/reports/qwen-0.5b-main-5000/training_report.json`
- `results/metrics/final/qwen-0.5b-main-5000_test_2500_v1/comparison.json` and system subfolders
- `results/error_analysis/diacritic_breakdown/diacritic_analysis.json`
- `results/metrics/robustness/robustness_summary.json`
- `results/reports/dataset_cleaning.json`, `tokenizer_normalization.json`, `chunking_report.json`

## Limitations and future work

Improve copying through constrained decoding or alignment-aware supervision, explore larger training subsets, add partial-input augmentation and evaluate on a larger human-reviewed MSA dataset. Report any new post-processing results separately. Do not tune on the test set.

## License

The code in this repository is released under the [MIT License](LICENSE), copyright 2026 Ahmed Sameh. The Tashkeela benchmark (Fadel et al., 2019) and the Qwen2.5-0.5B-Instruct model are not part of this repository and keep their own licenses and attribution. See the references below.

## References

1. Course brief, *NLP Project Ideas (Decoder-Only)*, Project 7.
2. Fadel et al. (2019), cleaned Tashkeela benchmark and official scoring suite (see original repository in data/raw/tashkeela).
3. Qwen2.5-0.5B-Instruct model card, pinned model revision stated above.
4. Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023).
5. Project-generated experiment logs and official scoring files listed above.
