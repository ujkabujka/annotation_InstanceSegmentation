@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || py -3.10 -m venv .venv || goto failed
)
if exist wheels (
    .venv\Scripts\python.exe -m pip install --no-index --find-links wheels -r requirements.txt || goto failed
) else (
    .venv\Scripts\python.exe -m pip install -r requirements.txt || goto failed
)
.venv\Scripts\python.exe -m panel_annotator || goto failed
exit /b 0
:failed
echo Install 64-bit Python 3.12 or 3.10.6 and check the messages above.
pause
exit /b 1
