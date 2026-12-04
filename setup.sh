#!/usr/bin/env bash
set -euo pipefail

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Error: ffmpeg is not installed. Install it first (e.g., 'brew install ffmpeg' or 'sudo apt install ffmpeg')."
  exit 1
fi

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example — add your GEMINI_API_KEY or OPENAI_API_KEY."
fi

echo ""
echo "Setup complete! Run:"
echo "  source .venv/bin/activate"
echo "  streamlit run app.py"
