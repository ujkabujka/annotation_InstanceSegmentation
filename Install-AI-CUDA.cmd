@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -I install_cuda.py
) else (
    py -3.10 -V >nul 2>&1
    if errorlevel 1 (
        python -I install_cuda.py
    ) else (
        py -3.10 -I install_cuda.py
    )
)
set "result=%errorlevel%"
popd
if not "%result%"=="0" echo Setup failed. Check the messages above and the README. Requires 64-bit Python 3.10.6.
pause
exit /b %result%
