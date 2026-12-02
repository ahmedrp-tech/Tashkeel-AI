import os
import sys
import subprocess
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

HELPERS_DIR = (
    ROOT_DIR / "data/raw/tashkeela/helpers"
)

SCORER_PATH = (
    HELPERS_DIR / "diacritization_stat.py"
)


def run_official_scorer(gold_path, prediction_path):

    gold_path = Path(gold_path).resolve()
    prediction_path = Path(prediction_path).resolve()

    if not SCORER_PATH.exists():
        raise FileNotFoundError(SCORER_PATH)

    if not gold_path.exists():
        raise FileNotFoundError(gold_path)

    if not prediction_path.exists():
        raise FileNotFoundError(prediction_path)

    command = [
        sys.executable,
        str(SCORER_PATH),
        "-ofp",
        str(gold_path),
        "-tfp",
        str(prediction_path),
        "-s",
        "Fadel",
    ]

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(
        command,
        cwd=HELPERS_DIR,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    if result.returncode != 0:

        raise RuntimeError(
            "Official scorer failed:\n"
            + result.stdout
            + result.stderr
        )

    return result.stdout