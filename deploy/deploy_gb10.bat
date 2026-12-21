@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy_gb10.ps1" %*
if errorlevel 1 pause
