@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found. Run setup first:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -e .
    pause
    exit /b 1
)
echo Starting FPV Analog Upscaler Web GUI on http://127.0.0.1:8765 ...
".venv\Scripts\fpv-analog-upscaler.exe" gui --port 8765
pause
