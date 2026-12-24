@echo off
setlocal
pushd "%~dp0"
title Relight - make a copy to share
if not exist ".venv\Scripts\python.exe" (
  echo This only works in the folder Relight was made in.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" scripts\make_shareable.py
if errorlevel 1 echo. & echo The copy was not finished. The reason is shown above.
echo.
pause
