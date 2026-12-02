@echo off
setlocal
cd /d "%~dp0\.."
set ENV_NAME=frwa-py311-cuda128
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1

echo [1/6] Checking Conda...
where conda >nul 2>nul
if errorlevel 1 (
  echo ERROR: Conda was not found on PATH. Open Anaconda Prompt or add Conda to PATH.
  pause
  exit /b 1
)

echo [2/6] Creating clean %ENV_NAME% with Python 3.11...
conda env list | findstr /R /C:"^%ENV_NAME% " >nul 2>nul
if errorlevel 1 (
  call conda create -y -n %ENV_NAME% python=3.11 pip
  if errorlevel 1 exit /b 1
) else (
  echo ERROR: Environment %ENV_NAME% already exists.
  echo To avoid dependency pollution, run scripts\rebuild_clean_py311_cuda128.bat or remove it manually.
  pause
  exit /b 1
)

echo [3/6] Activating %ENV_NAME%...
call conda activate %ENV_NAME%
if errorlevel 1 (
  echo ERROR: Could not activate %ENV_NAME%. Try running this script from Anaconda Prompt.
  pause
  exit /b 1
)

echo [4/6] Installing agent dependencies...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 1
python -m pip install --no-cache-dir --isolated -r requirements.txt
if errorlevel 1 exit /b 1

echo [5/6] Installing PyTorch CUDA 12.8 packages...
python -m pip install --no-cache-dir --isolated -r requirements-gpu-cu128.txt
if errorlevel 1 exit /b 1

echo [6/6] Verifying environment...
python scripts\check_environment.py --strict-python --gpu
if errorlevel 1 (
  echo Environment verification failed. Read the messages above before running live mode.
  pause
  exit /b 1
)

echo.
python -m pip check
if errorlevel 1 (
  echo ERROR: pip check failed. The environment is polluted or missing dependencies.
  pause
  exit /b 1
)

echo Python 3.11 CUDA 12.8 agent environment is ready.
echo Start with: scripts\start_agent_py311.bat
pause
endlocal
