@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\.python\python.exe"
if not exist "%PY%" set "PY=python"
set "PYTHONPATH=%ROOT%\.deps;%ROOT%"
"%PY%" -m archloom.main --ui-tour "%~1"
if errorlevel 1 pause
