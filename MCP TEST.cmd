@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0chat\Start-McpTest.ps1" -Setup
if errorlevel 1 (
    pause
    exit /b 1
)
