@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Run Start.cmd or the AI installer first to create .venv.
    goto failed
)
set "FLAVOR=cpu"
set "PACKAGE=onnxruntime"
set "OTHER=onnxruntime-gpu"
set "EXTRA="
set "TARGET=%~1"
if /i "%~1"=="export" (
    set "EXTRA=onnx==1.19.1"
    "%PY%" -m pip show onnxruntime-gpu >nul 2>&1
    if not errorlevel 1 set "TARGET=cuda"
)
if /i "%TARGET%"=="cuda" (
    set "FLAVOR=cuda"
    set "PACKAGE=onnxruntime-gpu"
    set "OTHER=onnxruntime"
)
"%PY%" -m pip show %OTHER% >nul 2>&1
if not errorlevel 1 (
    echo %OTHER% is already installed. Choose one ONNX Runtime distribution per environment.
    goto failed
)
set "SOURCE="
if exist wheels-onnx (
    set "SOURCE=--no-index --find-links wheels-onnx\%FLAVOR%"
)
"%PY%" -m pip install --only-binary=:all: %SOURCE% %PACKAGE%==1.23.2 %EXTRA% || goto failed
"%PY%" -m pip check || goto failed
"%PY%" -c "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())" || goto failed
if defined EXTRA (
    "%PY%" -c "import torch, onnx; print('Export ready', torch.__version__, onnx.__version__)" || goto failed
)
echo ONNX Runtime installed. Use Models - Test Model to verify the actual device.
pause
exit /b 0
:failed
echo ONNX setup failed. Conversion requires the AI environment first.
pause
exit /b 1
