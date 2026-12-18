@echo off
rem Double-click to start Anime Mirror. Extra options pass through, e.g.: start.bat --preset turbo_fast
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Anime Mirror isn't set up yet. Run setup.ps1 first ^(see README.md^).
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m anime_mirror %*
if errorlevel 1 pause
