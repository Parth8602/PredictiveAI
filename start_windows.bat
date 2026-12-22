@echo off
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 (
  python -m venv .venv
) else (
  py -3.12 -m venv .venv
  if errorlevel 1 py -3 -m venv .venv
)
if errorlevel 1 goto failed
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Starting PredictiveAI at http://127.0.0.1:8000
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup failed. See README.md or copy the terminal error.
pause
exit /b 1
