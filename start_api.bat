@echo off
REM Starts the Pehchaan API. Then open http://127.0.0.1:8000/docs in a browser.
REM Uses the final GPU-trained model if it exists, otherwise the CPU preview model.
cd /d "%~dp0"
REM Keep every cache/temp file inside this folder (nothing extra on C:)
set "PIP_CACHE_DIR=%~dp0.cache\pip"
set "TEMP=%~dp0.cache\tmp"
set "TMP=%~dp0.cache\tmp"
set "TORCH_HOME=%~dp0.cache\torch"
set "MPLCONFIGDIR=%~dp0.cache\mpl"
set "JUPYTER_RUNTIME_DIR=%~dp0.cache\jupyter"
if not exist "%~dp0.cache\tmp" mkdir "%~dp0.cache\tmp"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if not exist models\pehchaan-face-cnn-0.1.pt (
  echo Final model not found - using the CPU preview model in models\preview\
  set PEHCHAAN_STAGE=preview
)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
pause
