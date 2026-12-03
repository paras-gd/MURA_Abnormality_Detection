@echo off
REM Trains ResNet50, VGG16 and Xception, then evaluates the ensemble.
REM Keep the laptop plugged in and stop it from sleeping while this runs.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python check_setup.py
echo.
python train.py --model all
if errorlevel 1 (
  echo Training stopped with an error. See the message above.
  pause
  exit /b 1
)
python evaluate.py
echo.
echo Done. Start the website with run_app.bat
pause
