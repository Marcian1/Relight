@echo off
setlocal
pushd "%~dp0"
title Relight
if not exist "app\launch.py" goto incomplete
set "PY=runtime\python.exe"
if exist "runtime\setup-unfinished.txt" goto setup
if exist "%PY%" goto models
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto setup
"%PY%" -c "import sys" >nul 2>nul
if errorlevel 1 goto broken

:models
if exist "models\flux-gguf\flux-2-klein-4b-Q4_K_M.gguf" goto run

:setup
if not exist "scripts\setup.ps1" goto incomplete
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\setup.ps1"
if errorlevel 1 (
  pause
  exit /b 1
)
set "PY=runtime\python.exe"

:run
echo Relight is starting. Your browser opens when it is ready.
echo The first start can take a minute or two.
echo Keep this window open while you edit. Close it to stop Relight.
"%PY%" -m app.launch
echo.
echo Relight has stopped. If it stopped by itself, the reason is shown above.
pause
exit /b

:incomplete
echo.
echo Some of Relight's files are missing.
echo If you opened this from inside a zip file, close it, right-click the zip,
echo choose Extract All, and start Relight from the extracted folder.
echo.
pause
exit /b 1

:broken
echo.
echo This copy of Relight only works on the PC it was made on.
echo Delete the .venv folder here and start again: Relight then downloads what it needs.
echo.
pause
exit /b 1
