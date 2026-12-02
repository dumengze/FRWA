@echo off
setlocal
cd /d "%~dp0\.."
set PYTHONUTF8=1
python scripts\check_environment.py
if errorlevel 1 (
  echo.
  echo Environment check found missing components. Install requirements or start Ollama, then retry.
  pause
  exit /b 1
)
python app.py
endlocal
