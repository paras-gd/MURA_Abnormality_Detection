@echo off
REM 5-10 minute test run: trains each model for 1 epoch on 2000 images.
REM Use this first to make sure everything works before the full training.
REM (The models it makes are weak - the full run in train_all.bat replaces them.)
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python train.py --model all --epochs 1 --quick 2000
if errorlevel 1 (
  pause
  exit /b 1
)
python evaluate.py --quick 300
echo.
echo Test run worked. You can open the website now with run_app.bat,
echo or start the real training with train_all.bat
pause
