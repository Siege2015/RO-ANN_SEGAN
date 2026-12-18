@echo off
rem Double-click this file: installs what is needed, runs the full Chapter 6 study,
rem and writes the workbook and all eight figures into the outputs folder.
cd /d "%~dp0"
py -m pip install -q -r requirements.txt || python -m pip install -q -r requirements.txt
py run_sweep.py || python run_sweep.py
echo.
echo Finished. Results are in the outputs folder.
pause
