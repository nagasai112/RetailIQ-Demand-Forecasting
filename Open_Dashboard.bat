@echo off
cd /d "%~dp0"
if not exist "outputs\run\summary.json" (
  echo Run the notebook through section 5 before opening the dashboard.
  pause
  exit /b 1
)
python -m streamlit run app.py
pause
