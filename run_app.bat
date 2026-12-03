@echo off
REM Starts the demo website at http://127.0.0.1:5000
cd /d "%~dp0"
call .venv\Scripts\activate.bat
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:5000"
python app.py
pause
