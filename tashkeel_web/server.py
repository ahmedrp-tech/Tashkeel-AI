from pathlib import Path
import json, os, re, sys, threading, time, unicodedata
from functools import lru_cache
from difflib import SequenceMatcher
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(os.environ.get("TASHKEEL_ROOT", Path(__file__).resolve().parent.parent)).resolve()
sys.path.insert(0, str(ROOT))
STATIC = Path(__file__).resolve().parent / "static"
RUN = "qwen-0.5b-main-5000"
MODEL = "qwen-0.5b"
FINAL = ROOT / "results/metrics/final" / (RUN + "_test_2500_v1")
ADAPTER = ROOT / "checkpoints" / RUN / "final_adapter"
app = FastAPI(title="Tashkeel AI", version="1.0.0")
app.mount("/assets", StaticFiles(directory=STATIC), name="assets")
lock = threading.Lock()
MARKS = re.compile(r"[\u064b-\u0652]")

def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None

def count_lines(path):
    if not path.exists(): return None
    with path.open(encoding="utf-8-sig") as f:
        return sum(bool(line.strip()) for line in f)

@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")

@app.get("/api/status")
def status():
    return {"adapter_ready": (ADAPTER / "adapter_config.json").is_file(),
            "model": "Qwen2.5-0.5B-Instruct", "run_name": RUN,
            "reports_ready": (FINAL / "comparison.json").is_file(),
            "engine_loaded": engine.cache_info().currsize > 0}

@app.get("/api/reports")
def reports():
    reports = ROOT / "results/reports"
    processed = ROOT / "data/processed"
    return {
        "status": status(),
        "dataset": {"train": count_lines(processed/"train.jsonl"),
                    "train_clean": count_lines(processed/"train_clean.jsonl"),
                    "validation": count_lines(processed/"validation.jsonl"),
                    "test": count_lines(processed/"test.jsonl"),
                    "statistics": read_json(processed/"dataset_statistics.json"),
                    "validation_report": read_json(reports/"dataset_validation.json"),
                    "cleaning": read_json(reports/"dataset_cleaning.json")},
        "training": read_json(reports/RUN/"training_report.json"),
        "pilot": read_json(reports/"qwen-0.5b-pilot/training_report.json"),
        "small": read_json(reports/"qwen-0.5b-small-500/training_report.json"),
        "tokenizer": read_json(reports/"tokenizer_normalization.json"),
        "chunking": read_json(reports/"chunking_report.json"),
        "benchmark": read_json(FINAL/"comparison.json"),
        "systems": {s: read_json(FINAL/s/"metrics.json") for s in ("no-diacritics","zero-shot","fine-tuned")},
        "breakdown": read_json(ROOT/"results/error_analysis/diacritic_breakdown/diacritic_analysis.json"),
        "robustness": read_json(ROOT/"results/metrics/robustness/robustness_summary.json")
    }

@app.get("/api/examples")
def examples():
    path = FINAL/"fine-tuned/predictions.jsonl"
    if not path.exists(): return []
    output = []
    counts = {True:0,False:0}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            valid = bool(row.get("valid"))
            if counts[valid] < 4:
                output.append({k:row.get(k) for k in ("id","input","reference","raw_prediction","scorer_prediction","valid","status")})
                counts[valid] += 1
            if min(counts.values()) >= 4: break
    return output

@lru_cache(maxsize=1)
def engine():
    from src.evaluation.final_evaluation import load_system
    return load_system("fine-tuned", MODEL, RUN)

class Request(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    preserve_partial: bool = False

def recover_diacritics(original, prediction):
    """Transfer marks only from exactly matching whitespace-delimited tokens."""
    words = list(re.finditer(r"\S+", original))
    predicted = prediction.split()
    base = lambda text: MARKS.sub("", text)
    matcher = SequenceMatcher(
        None, [base(w.group()) for w in words],
        [base(w) for w in predicted], autojunk=False,
    )
    replacements = {}
    for a, b, size in matcher.get_matching_blocks():
        for i in range(size):
            replacements[a + i] = predicted[b + i]
    output = original
    recovered = 0
    for i in reversed(range(len(words))):
        if i not in replacements:
            continue
        word = words[i]
        replacement = replacements[i]
        if replacement != word.group():
            output = output[:word.start()] + replacement + output[word.end():]
            recovered += 1
    if base(output) != base(original):
        return original, 0
    return output, recovered

@app.post("/api/diacritize")
def diacritize(request: Request):
    if not request.text.strip(): raise HTTPException(422,"Enter Arabic text.")
    if not re.search(r"[\u0621-\u064a]",request.text): raise HTTPException(422,"Enter Arabic text.")
    if not status()["adapter_ready"]: raise HTTPException(503,"Trained adapter not found. Check checkpoints/qwen-0.5b-main-5000/final_adapter.")
    try:
        from src.evaluation.final_evaluation import predict_block
        from src.evaluation.evaluation_pipeline import validate_prediction
        with lock:
            start = time.perf_counter()
            model, tokenizer = engine()
            text = unicodedata.normalize("NFC",request.text)
            lines = text.splitlines(keepends=True)
            prepared = []
            endings = []
            for line in lines:
                body = line.rstrip("\r\n")
                endings.append(line[len(body):])
                prepared.append(body if request.preserve_partial else MARKS.sub("",body))
            positions = [i for i,x in enumerate(prepared) if x.strip()]
            raw = prepared.copy()
            for offset in range(0,len(positions),32):
                batch = positions[offset:offset+32]
                generated = predict_block(model, tokenizer,[{"input":prepared[i]} for i in batch],16,45)
                for i,p in zip(batch,generated): raw[i] = p
            safe = raw.copy()
            invalid = []
            recovered_words = 0
            for i in positions:
                valid, reason = validate_prediction(prepared[i],raw[i])
                if not valid:
                    safe[i], count = recover_diacritics(prepared[i], raw[i])
                    recovered_words += count
                    invalid.append({"line":i+1,"reason":reason})
            return {"output":"".join(s+e for s,e in zip(safe,endings)),
                    "raw_output":"".join(s+e for s,e in zip(raw,endings)),
                    "valid_lines":len(positions)-len(invalid),"total_lines":len(positions),
                    "invalid_lines":invalid,"seconds":round(time.perf_counter()-start,2),
                    "fallback_used":bool(invalid),
                    "recovered_words":recovered_words}
    except HTTPException: raise
    except Exception as exc:
        raise HTTPException(500, f"Inference failed: {type(exc).__name__}: {exc}") from exc

if __name__ == "__main__":
    import uvicorn
    import webbrowser
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8765")).start()
    uvicorn.run(app, host="127.0.0.1", port=8765)
