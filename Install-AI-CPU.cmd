@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || goto failed
)
if exist wheels (
    .venv\Scripts\python.exe -m pip install --no-index --find-links wheels -r ai-windows.txt || goto failed
) else (
    .venv\Scripts\python.exe -m pip install -r ai-windows.txt || goto failed
)
echo AI packages installed. Run Start.cmd.
pause
exit /b 0
:failed
pause
exit /b 1
