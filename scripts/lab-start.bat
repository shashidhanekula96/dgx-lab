@echo off
REM Windows launcher: DGX Lab runs on Linux or macOS, so this starts scripts/lab-start inside WSL.
setlocal
cd /d "%~dp0.."
where wsl >nul 2>&1
if %ERRORLEVEL%==0 (
  wsl -e bash "./scripts/lab-start" %*
  exit /b %ERRORLEVEL%
)
echo DGX Lab needs Linux or macOS. Install WSL (wsl --install), then run:
echo   ./startup.sh
exit /b 1
