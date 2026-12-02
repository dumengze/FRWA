@echo off
setlocal EnableExtensions
cd /d "%~dp0\.."
set ENV_NAME=frwa-py311-cuda128
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1

echo This script creates a NEW isolated environment: %ENV_NAME%
echo It does not modify unrelated Conda environments.
echo.

where conda >nul 2>nul
if errorlevel 1 (
  echo ERROR: Conda was not found on PATH. Open Anaconda Prompt or add Conda to PATH.
  pause
  exit /b 1
)

echo [1/7] Removing old %ENV_NAME% if it exists...
conda env list | findstr /R /C:"^%ENV_NAME% " >nul 2>nul
if not errorlevel 1 (
  call conda remove -y -n %ENV_NAME% --all
  if errorlevel 1 exit /b 1
)

echo [2/7] Creating clean Python 3.11 environment...
call conda create -y -n %ENV_NAME% python=3.11 pip
if errorlevel 1 exit /b 1

echo [3/7] Activating %ENV_NAME%...
call conda activate %ENV_NAME%
if errorlevel 1 (
  echo ERROR: Could not activate %ENV_NAME%. Try running this script from Anaconda Prompt.
  pause
  exit /b 1
)

echo [4/7] Verifying that pip belongs to this conda environment...
python -c "import sys; print(sys.executable); assert '%ENV_NAME%' in sys.executable, sys.executable"
if errorlevel 1 (
  echo ERROR: Python executable is not inside %ENV_NAME%. Stop to avoid polluting another environment.
  pause
  exit /b 1
)
python -m pip --version
if errorlevel 1 exit /b 1

echo [5/7] Installing agent dependencies in isolated mode...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 1
python -m pip install --no-cache-dir --isolated -r requirements.txt
if errorlevel 1 exit /b 1

echo [6/7] Checking pip dependency consistency...
python -m pip check
if errorlevel 1 (
  echo ERROR: pip check failed. This usually means the environment is not clean or user-site packages are leaking in.
  echo Try opening a fresh Anaconda Prompt and rerun this script.
  pause
  exit /b 1
)

echo [7/7] Verifying agent environment...
python scripts\check_environment.py --strict-python
if errorlevel 1 (
  echo Environment verification failed. Read the messages above.
  pause
  exit /b 1
)

echo.
echo Clean agent environment is ready.
echo To start:
echo   conda activate %ENV_NAME%
echo   python app.py
echo.
echo GPU packages are optional. Install them only if you need torch CUDA checks:
echo   python -m pip install --no-cache-dir --isolated -r requirements-gpu-cu128.txt
pause
endlocal
