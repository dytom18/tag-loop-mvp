@echo off
setlocal
cd /d "%~dp0"
if not defined TAGLOOP_SKIP_BROWSER set "TAGLOOP_SKIP_BROWSER=false"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0ops\start.ps1"
if errorlevel 1 (
  echo.
  echo Startup failed. See logs\mvp.err.log and logs\jev.err.log.
  pause
  exit /b 1
)
echo.
echo Ready. The browser opens automatically. If needed, open http://127.0.0.1:4173/
exit /b 0
