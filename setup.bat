@echo off
where ffmpeg >nul 2>nul
if %errorlevel% neq 0 (
  echo Error: ffmpeg is not installed. Install it first ^(e.g., winget install Gyan.FFmpeg^).
  exit /b 1
)

python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium

if not exist .env (
  copy .env.example .env >nul
  echo Created .env from .env.example - add your GEMINI_API_KEY or OPENAI_API_KEY.
)

echo.
echo Setup complete! Run:
echo   .venv\Scripts\activate.bat
echo   streamlit run app.py
