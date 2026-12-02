@echo off
setlocal
cd /d "%~dp0"
call scripts\start_agent_py311.bat
endlocal
