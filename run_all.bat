@echo off
REM Runs the whole pipeline (resumable). Keep the laptop plugged in and sleep disabled.
cd /d "%~dp0"
REM Keep every cache/temp file inside this folder (nothing extra on C:)
set "PIP_CACHE_DIR=%~dp0.cache\pip"
set "TEMP=%~dp0.cache\tmp"
set "TMP=%~dp0.cache\tmp"
set "TORCH_HOME=%~dp0.cache\torch"
set "MPLCONFIGDIR=%~dp0.cache\mpl"
set "JUPYTER_RUNTIME_DIR=%~dp0.cache\jupyter"
if not exist "%~dp0.cache\tmp" mkdir "%~dp0.cache\tmp"
call .venv\Scripts\activate.bat
python run_all.py %*
pause
