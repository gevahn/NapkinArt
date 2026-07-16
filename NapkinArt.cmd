@echo off
setlocal
cd /d "%~dp0"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\launch.ps1" %*
set "NAPKIN_ART_EXIT=%ERRORLEVEL%"

if not "%NAPKIN_ART_EXIT%"=="0" (
  echo.
  echo Napkin Art could not start. See the message above.
  pause
)

exit /b %NAPKIN_ART_EXIT%
