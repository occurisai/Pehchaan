@echo off
REM One-time setup on the GPU laptop (Windows). Needs Python 3.11 and an NVIDIA driver.
cd /d "%~dp0"
REM Keep every cache/temp file inside this folder (nothing extra on C:)
set "PIP_CACHE_DIR=%~dp0.cache\pip"
set "TEMP=%~dp0.cache\tmp"
set "TMP=%~dp0.cache\tmp"
set "TORCH_HOME=%~dp0.cache\torch"
set "MPLCONFIGDIR=%~dp0.cache\mpl"
set "JUPYTER_RUNTIME_DIR=%~dp0.cache\jupyter"
if not exist "%~dp0.cache\tmp" mkdir "%~dp0.cache\tmp"
py -3.11 -m venv .venv || python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
REM CUDA 12.6 build of PyTorch (works with any recent NVIDIA driver). See https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU FOUND - check the NVIDIA driver')"
pause
