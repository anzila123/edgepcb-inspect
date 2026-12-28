@echo off
title EdgePCB-Inspect
cd /d "%~dp0"
setlocal
set "VENV=%LOCALAPPDATA%\edgepcb"
set "CHECK=import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) and sys.maxsize > 2**32 else 1)"

if exist "%VENV%\ready2.txt" goto run

echo.
echo  First start: installing what the demo needs.
echo  This happens once and can take a few minutes. Keep this window open.
echo.

set "PY="
py -3 -c "%CHECK%" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "%CHECK%" >nul 2>&1 && set "PY=python"
if not defined PY goto nopython

%PY% -m venv "%VENV%" || goto failed
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip || goto failed
"%VENV%\Scripts\python.exe" -m pip install -r pi\requirements_laptop.txt || goto failed
echo ok> "%VENV%\ready2.txt"

:run
"%VENV%\Scripts\python.exe" pi\demo.py
echo.
pause
exit /b

:nopython
echo  Python was not found, or its version is not supported.
echo  1. Go to https://www.python.org/downloads/ and install Python 3.12 or 3.13 (64-bit).
echo  2. On the first screen, tick "Add python.exe to PATH".
echo  3. Double-click START_DEMO again.
echo.
pause
exit /b 1

:failed
echo.
echo  The installation did not finish. Check your internet and double-click START_DEMO again.
echo  If it stops again, send Claude a screenshot of this window.
echo.
pause
exit /b 1
