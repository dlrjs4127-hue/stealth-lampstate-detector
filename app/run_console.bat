@echo off
rem ITS console launcher (ASCII only)
set PYEXE=D:\Cache\stealth_env\Scripts\python.exe
set PYTHONHOME=
set PYTHONPATH=
cd /d %~dp0..
start "" http://127.0.0.1:8770
"%PYEXE%" app\its_console.py
