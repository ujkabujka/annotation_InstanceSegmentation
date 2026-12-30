# Development

Use Python 3.12 or 3.10.6 x64. For NVIDIA setup see the [README](../README.md#vs-code-with-nvidia-cuda-on-windows). From the checkout run the following in PowerShell with uv installed.

```powershell
uv sync --frozen
.venv\Scripts\python -m panel_annotator
.venv\Scripts\python -m pytest -q
.venv\Scripts\ruff check .
```

Open the folder in VS Code, select the local .venv interpreter and use F5. Use Ctrl+Shift+V for Markdown. Tests use Qt offscreen by default. For Linux substitute .venv/bin and use a writable LOCALAPPDATA for temporary smoke runs. Normal application launches need a display.

Optional AI dependencies are separate so manual work requires no torch. On Windows use Install-AI-CPU.cmd. For CUDA use official matching PyTorch and torchvision binaries appropriate for the driver, plus segment-anything 1.0. The tested API versions are in ai.txt. Run the interpreter directly after installing extras because a fresh uv sync can prune them. For Linux CPU tests we used `uv pip install torch==2.8.0+cpu torchvision==0.23.0+cpu segment-anything==1.0 --index https://download.pytorch.org/whl/cpu`.

## Performance and ONNX tests

Run `python -m tools.benchmark_editor` in the application environment for median overlay, edit and warm atomic save timings. It constructs one 10000 × 8000 pixmap and 40 synthetic records with 800 eight-vertex polygons each. The overlay timing excludes image decoding and display compositing. The save test includes flush, fsync and replacement after a warm-up.

For ONNX integration tests, add `onnx==1.19.1` and one ONNX Runtime distribution (tested with `onnxruntime==1.23.2`). Then run `python -m pytest -q tests/test_onnx.py tests/test_conversion.py tests/test_performance.py`. Conversion tests also need PyTorch. Tests that generate graphs skip when the optional packages are absent. See [ONNX setup](ONNX.md) for the workstation installer.

## Build an offline copy from source

On a connected Windows x64 host with Python 3.12 run

```powershell
py -3.12 -m pip download --only-binary=:all: --require-hashes -r requirements.txt -r ai-windows.txt -d wheels
```

For Python 3.10.6 use the matching Python launcher, replace ai-windows.txt with ai-windows310.txt and generate that lock with the same compile command below using --python-version 3.10.6.

Transfer the source and wheels folder together. Leave .venv behind. Bring the matching official Python x64 installer and Microsoft Visual C++ 2015–2022 x64 runtime if needed. For CUDA prepare a separate compatible wheel set. The CPU lock applies to Windows only.

Refresh dependency lists after reviewing updates with `uv export --frozen --no-dev --no-emit-project --no-header -o requirements.txt` and `uv pip compile ai.txt --python-platform windows --python-version 3.12 --generate-hashes --no-header -o ai-windows.txt`.

## Offline CUDA

On a connected Windows x64 computer using Python 3.10.6, download the target PC's build from the [driver table](../README.md#one-click-nvidia-setup-on-windows). For cu128 use the following commands.

```powershell
py -3.10 -m pip download --only-binary=:all: -r requirements.txt -d wheels-cuda/cu128
py -3.10 -m pip download --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cu128 torch==2.8.0+cu128 torchvision==0.23.0+cu128 segment-anything==1.0 -d wheels-cuda/cu128
```

For cu126 change every cu128 to cu126. For cu118 also change the versions to torch 2.7.1 and torchvision 0.22.1. Transfer the complete wheels-cuda directory with the project. Install-AI-CUDA.cmd automatically uses the matching subfolder with pip's --no-index flag when present. A partial folder will cause installation to fail. Launch with `.venv\Scripts\python.exe -m panel_annotator` to skip subsequent package checks.
