@echo off
setlocal
cd /d "%~dp0"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" %*
if errorlevel 1 (
    echo.
    echo Windows setup failed. Scroll up for the error.
    pause
    exit /b 1
)

echo.
echo Windows setup completed successfully.
if not defined CI pause
exit /b 0
