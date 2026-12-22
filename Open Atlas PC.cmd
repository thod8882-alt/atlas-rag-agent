@echo off
cd /d "%~dp0"
"C:\Program Files\PowerShell\7\pwsh.exe" -NoProfile -NonInteractive -File "%~dp0start-atlas.ps1"
if errorlevel 1 exit /b 1
"%~dp0.venv\Scripts\python.exe" "%~dp0open_pc.py"
