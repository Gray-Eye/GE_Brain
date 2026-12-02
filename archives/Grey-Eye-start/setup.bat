@echo off
title Grey Eye Setup
echo ========================================
echo        Grey Eye — Setup
echo ========================================
echo.

REM Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Install Python 3.10+ from https://python.org
    pause
    exit /b 1
)

REM Create virtual environment
if not exist .venv (
    echo [1/5] Creating virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate.bat

REM Upgrade pip
echo [2/5] Upgrading pip...
python -m pip install --upgrade pip >nul 2>&1

REM Install dependencies
echo [3/5] Installing dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

REM Check Ollama
echo [4/5] Checking Ollama...
ollama --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARNING] Ollama not found. Install from https://ollama.com
    echo          Grey Eye will start in offline/commands-only mode.
) else (
    echo          Ollama detected!
)

REM Create .env if needed
if not exist .env (
    echo [5/5] Creating .env from template...
    copy .env.example .env >nul
    echo.
    echo [IMPORTANT] Edit .env to set your model:
    echo    notepad .env
) else (
    echo [5/5] .env already exists
)

echo.
echo ========================================
echo        Setup complete!
echo ========================================
echo.
echo Starting Grey Eye...
python main.py
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Grey Eye failed to start.
    echo         Check that Ollama is running and your model is pulled.
    pause
)
