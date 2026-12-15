@echo off
setlocal
cd /d "%~dp0"

rem First run: install everything, then open the window.
if not exist ".venv\Scripts\mai-blur-gui.exe" (
  call "%~dp0setup.bat" --quiet || exit /b 1
)

start "" ".venv\Scripts\mai-blur-gui.exe"
