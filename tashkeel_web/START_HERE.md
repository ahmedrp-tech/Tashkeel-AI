# Tashkeel AI — local web application

## Install on Windows (PowerShell)

1. Clone the repository and create the virtual environment as described in the main README. The trained adapter is not included and must be placed under `checkpoints/`.
2. From the project root:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r tashkeel_web/requirements-web.txt
   python -m tashkeel_web.server
   ```
3. The browser automatically opens http://127.0.0.1:8765. If it does not, open that URL manually.
4. Stop the local server with Ctrl+C. Start again with the same command.

The backend imports the existing `load_system`, `predict_block` and `validate_prediction` functions from your project. It loads the saved QLoRA adapter only when you first request generation. No training or checkpoint changes occur. All numerical result panels read the existing JSON files; absent reports display an unavailable state, never fabricated statistics.

## Notes

- This version uses a dependency-light HTML/CSS/JavaScript frontend and FastAPI, rather than requiring Node, Vite, or Streamlit. The design is responsive with dark/light themes.
- The server binds only to localhost and is intended for a local classroom demo.
- Existing marks are normally stripped to match training. The experimental checkbox passes partially marked text to the model.
- The safe output retains the input when model generation changes its base letters; raw output and invalid lines are shown separately.
- If the adapter is unavailable, verify `checkpoints/qwen-0.5b-main-5000/final_adapter/adapter_config.json`.
- Reports follow the paths previously produced by your scripts. Refresh reports with the top-right refresh button.
- If port 8765 is occupied: `python -m uvicorn tashkeel_web.server:app --host 127.0.0.1 --port 8766`, then open http://127.0.0.1:8766 manually.
