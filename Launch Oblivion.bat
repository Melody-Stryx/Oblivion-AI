@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "Unblock-File -LiteralPath '%~dp0launch.ps1' -ErrorAction SilentlyContinue; & '%~dp0launch.ps1'"
set "EXITCODE=%ERRORLEVEL%"
if not "%EXITCODE%"=="0" (
    echo.
    echo Oblivion launcher failed with exit code %EXITCODE%.
    pause
)
exit /b %EXITCODE%
