@echo off
setlocal
set "PROJ=O:\drama-auto-studio"
cd /d "%PROJ%"

set "PYTHON=%PROJ%\.venv\Scripts\python.exe"
set "HF_HOME=%PROJ%\hf_cache"
set "HF_HUB_CACHE=%PROJ%\hf_cache\hub"
set "TORCH_HOME=%PROJ%\hf_cache\torch"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"

if not exist "%PYTHON%" (
    echo [ERROR] Virtual environment not found at: %PYTHON%
    pause
    exit /b 1
)

netstat -ano | findstr ":7870 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo Autonomous Drama Studio already running at http://127.0.0.1:7870 — opening browser...
    start "" "http://127.0.0.1:7870"
    exit /b 0
)

echo Starting Autonomous Drama Studio at http://127.0.0.1:7870 ...
start "" "http://127.0.0.1:7870"
"%PYTHON%" "%PROJ%\scripts\studio_ui.py"
pause
