@echo off
setlocal
cd /d "%~dp0\.."
set ENV_NAME=frwa-py311-cuda128
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
call conda activate %ENV_NAME%
if errorlevel 1 (
  echo ERROR: Could not activate %ENV_NAME%. Run scripts\setup_py311_cuda128.bat first.
  pause
  exit /b 1
)
python scripts\check_environment.py --strict-python
if errorlevel 1 (
  echo Environment check failed. Run scripts\setup_py311_cuda128.bat first.
  pause
  exit /b 1
)
python app.py
endlocal
