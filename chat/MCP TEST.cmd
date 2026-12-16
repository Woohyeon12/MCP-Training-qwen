@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0Start-McpTest.ps1"
if errorlevel 1 pause
