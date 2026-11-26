@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
if errorlevel 1 goto failed
python run_analysis.py > console_log.txt 2>&1
if errorlevel 1 goto failed
echo Completed. Open results\REPORT.md or results\all_tables.xlsx
pause
exit /b 0
:failed
echo Failed. See console_log.txt and results\logs\execution.log
pause
exit /b 1
