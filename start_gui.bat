@echo off
cd /d "%~dp0"

if exist "python\python.exe" (
    echo Starting FPV Analog Upscaler (Portable) on http://127.0.0.1:8765 ...
    "python\python.exe" -m analog_upscaler.cli gui --port 8765
    pause
    exit /b %ERRORLEVEL%
)

if exist ".venv\Scripts\fpv-analog-upscaler.exe" (
    echo Starting FPV Analog Upscaler Web GUI on http://127.0.0.1:8765 ...
    ".venv\Scripts\fpv-analog-upscaler.exe" gui --port 8765
    pause
    exit /b %ERRORLEVEL%
)

echo [ERROR] No Python runtime found (neither portable python\ nor .venv\).
echo         If you cloned from GitHub, run install.bat first.
pause
exit /b 1
