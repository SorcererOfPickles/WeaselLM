@echo off
setlocal
rem Copies WeaselLM to a local folder (network drives trigger Windows "Open File - Security Warning"
rem and also make startup slow), then creates a desktop shortcut and launches it.

set "SRC=%~dp0"
if "%SRC:~-1%"=="\" set "SRC=%SRC:~0,-1%"
set "DST=%LOCALAPPDATA%\WeaselLM"

echo [1/3] Copying WeaselLM to "%DST%" ...
if not exist "%DST%" mkdir "%DST%"
rem Drop stale package folders from earlier builds so the import path stays unambiguous.
if exist "%DST%\archloom" rd /s /q "%DST%\archloom"
if exist "%DST%\tests" rd /s /q "%DST%\tests"
robocopy "%SRC%" "%DST%" /E /XD tests .pipcache __pycache__ .pytest_cache .git /NFL /NDL /NJH /NJS >nul
if errorlevel 8 (
    echo Copy failed. Check free disk space and try again.
    pause
    exit /b 1
)

echo [2/3] Creating desktop shortcut ...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ws = New-Object -ComObject WScript.Shell;" ^
  "$lnk = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\WeaselLM.lnk');" ^
  "$lnk.TargetPath = '%DST%\WeaselLM.vbs';" ^
  "$lnk.WorkingDirectory = '%DST%';" ^
  "$lnk.IconLocation = '%DST%\WeaselLM.vbs';" ^
  "$lnk.Description = 'WeaselLM - LLM architecture CAD';" ^
  "$lnk.Save()"

echo [3/3] Launching ...
start "" "%DST%\WeaselLM.vbs"
echo.
echo Done. Next time just double-click the "WeaselLM" shortcut on your desktop.
timeout /t 3 >nul
