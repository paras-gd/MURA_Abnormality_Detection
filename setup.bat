@echo off
REM One-time setup: creates a virtual environment and installs everything.
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (set PY=py -3) else (set PY=python)

%PY% --version >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 or 3.12 from python.org
  echo and tick "Add python.exe to PATH" during install. Then run this again.
  pause
  exit /b 1
)

if not exist .venv (
  echo Creating virtual environment...
  %PY% -m venv .venv
)
call .venv\Scripts\activate.bat

python -m pip install --upgrade pip
echo.
echo Installing PyTorch with CUDA (about 3 GB, takes a while)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
  echo PyTorch install failed. Check your internet connection and use Python 3.10 to 3.13.
  pause
  exit /b 1
)
echo.
echo Installing the other libraries...
pip install -r requirements.txt

echo.
python check_setup.py
echo.
echo Setup finished.
pause
