@echo off
set PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not exist "%PY%" set PY=python
set LOG=%~dp0install_rag_deps.log
echo [setup] Starting dependency installation... > "%LOG%"
echo [setup] Python: %PY% >> "%LOG%"
date /t >> "%LOG%"
echo [1/4] Upgrading pip... >> "%LOG%"
"%PY%" -m pip install --upgrade pip -q >> "%LOG%" 2>&1
echo [2/4] Installing PyTorch CUDA 12.4... >> "%LOG%"
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 -q >> "%LOG%" 2>&1
echo torch install exit code: %ERRORLEVEL% >> "%LOG%"
echo [3/4] Installing transformers / accelerate / einops... >> "%LOG%"
"%PY%" -m pip install transformers accelerate einops -q >> "%LOG%" 2>&1
echo [4/4] Installing numpy / requests / tqdm / pypdf / bs4 / lxml... >> "%LOG%"
"%PY%" -m pip install numpy requests tqdm pypdf beautifulsoup4 lxml -q >> "%LOG%" 2>&1
echo [5/4] Verifying... >> "%LOG%"
"%PY%" -c "import torch,transformers,numpy,requests; print('torch:',torch.__version__,'CUDA:',torch.cuda.is_available()); print('transformers:',transformers.__version__)" >> "%LOG%" 2>&1
echo [Done] >> "%LOG%"
echo Setup complete. See install_rag_deps.log
pause
