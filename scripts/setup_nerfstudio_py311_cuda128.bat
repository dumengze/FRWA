@echo off
setlocal
cd /d "%~dp0\.."
set ENV_NAME=nerfstudio311
set PYTHONUTF8=1

echo This optional script prepares a separate reconstruction environment.
echo The control agent uses frwa-py311-cuda128; Nerfstudio commands can use %ENV_NAME%.
echo.
where conda >nul 2>nul
if errorlevel 1 (
  echo ERROR: Conda was not found on PATH. Open Anaconda Prompt or add Conda to PATH.
  pause
  exit /b 1
)

conda env list | findstr /R /C:"^%ENV_NAME% " >nul 2>nul
if errorlevel 1 (
  call conda create -y -n %ENV_NAME% python=3.11
  if errorlevel 1 exit /b 1
) else (
  call conda install -y -n %ENV_NAME% python=3.11
  if errorlevel 1 exit /b 1
)
call conda activate %ENV_NAME%
if errorlevel 1 exit /b 1
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 1
python -m pip install -r requirements-gpu-cu128.txt
if errorlevel 1 exit /b 1
python -m pip install ninja cmake
if errorlevel 1 exit /b 1
python -m pip install nerfstudio
if errorlevel 1 (
  echo Nerfstudio install failed. Check compiler, CUDA, and package logs above.
  pause
  exit /b 1
)
python -c "import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda device')"
if errorlevel 1 exit /b 1

echo.
echo Nerfstudio environment is ready. In System Readiness set Conda environment to: %ENV_NAME%
pause
endlocal
