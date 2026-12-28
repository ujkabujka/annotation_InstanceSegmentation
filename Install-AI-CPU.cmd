@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || py -3.10 -m venv .venv || goto failed
)
set "AI_LOCK=ai-windows.txt"
.venv\Scripts\python.exe -c "import sys; sys.exit(sys.version_info[:2] != (3, 10))" && set "AI_LOCK=ai-windows310.txt"
if exist wheels (
    .venv\Scripts\python.exe -m pip install --no-index --find-links wheels -r "%AI_LOCK%" || goto failed
) else (
    .venv\Scripts\python.exe -m pip install -r "%AI_LOCK%" || goto failed
)
echo AI packages installed. Run Start.cmd.
pause
exit /b 0
:failed
pause
exit /b 1
