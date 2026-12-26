@echo off
cd /d "%~dp0"
if not exist "data\m5\calendar.csv" goto missing
if not exist "data\m5\sales_train_evaluation.csv" goto missing
python -m pip install -r requirements.txt || goto fail
python train.py || goto fail
call Open_Dashboard.bat
exit /b
:missing
echo Place calendar.csv and sales_train_evaluation.csv in data\m5 first.
:fail
pause
exit /b 1
