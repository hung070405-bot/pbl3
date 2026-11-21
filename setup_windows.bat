@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Can cai Python 3.11 hoac 3.12, bat Add Python to PATH.
  pause
  exit /b 1
)
py -3 -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" run.py doctor
if errorlevel 1 goto fail
echo Cai dat xong. Mo start_windows.bat de chay demo.
pause
exit /b 0
:fail
echo Cai dat chua thanh cong. Xem loi phia tren.
pause
exit /b 1
