# Development

Use Python 3.12 x64. From the checkout run the following in PowerShell with uv installed.

```powershell
uv sync --frozen
.venv\Scripts\python -m panel_annotator
.venv\Scripts\python -m pytest -q
.venv\Scripts\ruff check .
```

Open the folder in VS Code, select the local .venv interpreter and use F5. Use Ctrl+Shift+V for Markdown. Tests use Qt offscreen by default. For Linux substitute .venv/bin and use a writable LOCALAPPDATA for temporary smoke runs. Normal application launches need a display.

Optional AI dependencies are separate so manual work requires no torch. On Windows use Install-AI-CPU.cmd. For CUDA use official matching PyTorch and torchvision binaries appropriate for the driver, plus segment-anything 1.0. The tested API versions are in ai.txt. Run the interpreter directly after installing extras because a fresh uv sync can prune them. For Linux CPU tests we used `uv pip install torch==2.8.0+cpu torchvision==0.23.0+cpu segment-anything==1.0 --index https://download.pytorch.org/whl/cpu`.

## Build an offline copy from source

On a connected Windows x64 host with Python 3.12 run

```powershell
py -3.12 -m pip download --only-binary=:all: --require-hashes -r requirements.txt -r ai-windows.txt -d wheels
```

Transfer the source and wheels folder together. Leave .venv behind. Bring the official Python 3.12 x64 installer and Microsoft Visual C++ 2015–2022 x64 runtime if needed. For CUDA prepare a separate compatible wheel set. The CPU lock applies to Windows only.

Refresh dependency lists after reviewing updates with `uv export --frozen --no-dev --no-emit-project --no-header -o requirements.txt` and `uv pip compile ai.txt --python-platform windows --python-version 3.12 --generate-hashes --no-header -o ai-windows.txt`.
