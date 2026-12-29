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
if /i "%~1"=="cuda" (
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
"%PY%" -m pip install --only-binary=:all: %SOURCE% %PACKAGE%==1.23.2 || goto failed
"%PY%" -m pip check || goto failed
"%PY%" -c "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())" || goto failed
echo ONNX Runtime installed. Use Models - Test Model to verify the actual device.
pause
exit /b 0
:failed
echo ONNX setup failed.
pause
exit /b 1
