# Tashkeel AI local web application

Follow the [Windows quick start](../README.md#quick-start-windows-powershell) to install the runtime and download the trained adapter. Then open [http://127.0.0.1:8765](http://127.0.0.1:8765).

After setup, use `.\.venv\Scripts\python.exe -m tashkeel_web.server` from the repository root to start the app again. Stop it with Ctrl+C.

If port 8765 is occupied, use a different port and open it manually.

```powershell
.\.venv\Scripts\python.exe -m uvicorn tashkeel_web.server:app --host 127.0.0.1 --port 8766
```
