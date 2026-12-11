@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE="
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
) else if exist "C:\Users\woosm\anaconda3\python.exe" (
    set "PY_EXE=C:\Users\woosm\anaconda3\python.exe"
    set "PATH=C:\Users\woosm\anaconda3;C:\Users\woosm\anaconda3\Scripts;C:\Users\woosm\anaconda3\Library\bin;%PATH%"
) else (
    set "PY_EXE=python"
)

echo Using Python: %PY_EXE%
echo Starting WT-EXAFS Studio local web server...
"%PY_EXE%" scripts\launch_app.py %*
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to launch WT-EXAFS Studio.
    echo If dependencies are missing, run:
    echo   "%PY_EXE%" -m pip install -e ".[app]"
    pause
)
