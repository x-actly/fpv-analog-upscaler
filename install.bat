@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   FPV Analog Upscaler - One-Click Windows Setup
echo ============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10-3.12 was not found on PATH.
    echo         Download Python from https://www.python.org/downloads/
    echo         or use the Portable ZIP from GitHub Releases (no Python needed!).
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Virtual environment (.venv) already exists.
)

echo [2/3] Installing FPV Analog Upscaler & DirectML dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 (
    echo [ERROR] pip install failed. Check your internet connection and Python version (3.10-3.12).
    pause
    exit /b 1
)

echo [3/3] Checking FFmpeg & GPU hardware...
if not exist "bin\ffmpeg.exe" (
    where ffmpeg >nul 2>&1
    if errorlevel 1 (
        echo [WARN] FFmpeg was not found on PATH. Attempting installation via winget...
        where winget >nul 2>&1
        if not errorlevel 1 (
            winget install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements
            echo [INFO] Please reopen your terminal or double-click start_gui.bat once installation completes.
        ) else (
            echo [WARN] Please install FFmpeg (e.g. from https://github.com/BtbN/FFmpeg-Builds/releases)
            echo        and place ffmpeg.exe + ffprobe.exe on PATH or inside the bin\ folder.
        )
    )
)

".venv\Scripts\fpv-analog-upscaler.exe" check
echo.
echo Setup complete! Double-click start_gui.bat to launch the Web GUI.
pause
