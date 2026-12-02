@echo off
setlocal
cd /d "%~dp0"
call scripts\setup_py311_cuda128.bat
endlocal
