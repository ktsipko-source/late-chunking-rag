@echo off
title RAG Learn - embed documents on the GPU
set PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not exist "%PY%" set PY=python
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
chcp 65001 > nul
cd /d "%~dp0"
"%PY%" -X utf8 "%~dp0rag_learn.py" %*
pause
