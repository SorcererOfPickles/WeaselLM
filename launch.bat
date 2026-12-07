@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "LOGDIR=%USERPROFILE%\.archloom\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set "LOG=%LOGDIR%\launcher.log"

set "PY=%ROOT%\.python\python.exe"
if not exist "%PY%" set "PY=python"

set "PYTHONPATH=%ROOT%\.deps;%ROOT%"
"%PY%" -m archloom.main ui 1>>"%LOG%" 2>&1
if errorlevel 1 (
    echo.
    echo [WeaselLM] Startup failed. See "%LOG%" for details.
    pause
)
