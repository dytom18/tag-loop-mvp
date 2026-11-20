@echo off
setlocal
cd /d "%~dp0"
set TAGLOOP_SKIP_BROWSER=true
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0ops\start.ps1"
if errorlevel 1 (
  echo.
  echo Startup failed. See logs\mvp.err.log and logs\jev.err.log.
  pause
  exit /b 1
)
echo.
echo Open http://127.0.0.1:4173/ in your browser.
exit /b 0
