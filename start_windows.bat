@echo off
cd /d "%~dp0"
py -m pip install -r requirements.txt
if errorlevel 1 (
  echo Required packages could not be installed.
  pause
  exit /b 1
)
py -m streamlit run main.py
pause
