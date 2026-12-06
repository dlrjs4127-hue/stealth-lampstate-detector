@echo off
rem Stealth lamp watch launcher (ASCII only: cmd reads this file as cp949)
rem usage: run_watch.bat "<frame folder or mp4>" [options]
setlocal
set PYEXE=D:\Cache\stealth_env\Scripts\python.exe
set ROOT=%~dp0..
set PYTHONHOME=
set PYTHONPATH=
if "%~1"=="" (
  echo usage: run_watch.bat ^<frame folder or mp4^> [--combine rescue] [--stride 10]
  echo example: run_watch.bat "D:\Cache\its_night\2026-12-06_0430"
  exit /b 1
)
"%PYEXE%" "%ROOT%\app\stealth_lamp_watch.py" --input %*
echo.
echo Done. Open report.html in the output folder.
pause