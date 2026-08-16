@echo off
set PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not exist "%PY%" set PY=python
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
chcp 65001 > nul
"%PY%" -X utf8 "%~dp0ping_server.py"
pause
