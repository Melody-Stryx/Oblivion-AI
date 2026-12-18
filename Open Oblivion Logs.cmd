@echo off
setlocal
set "LOG_DIR=%LOCALAPPDATA%\Oblivion\logs"
if not defined LOCALAPPDATA set "LOG_DIR=%TEMP%\Oblivion\logs"
if not exist "%LOG_DIR%" (
  echo Oblivion's log folder does not exist yet:
  echo "%LOG_DIR%"
  echo.
  echo Start Oblivion once, then run this shortcut again.
  pause
  exit /b 1
)
start "Oblivion Logs" explorer.exe "%LOG_DIR%"
endlocal
