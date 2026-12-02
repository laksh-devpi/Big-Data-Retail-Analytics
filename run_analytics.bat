@echo off
setlocal
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python data\generate_data.py --customers 4000 --seed 42 --out data
python analytics\run_all.py
if errorlevel 1 echo Analytics pipeline returned an error. Review the terminal output above.
pause
