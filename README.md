---
title: Lecture2PDF
emoji: 📘
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Automated Lecture-to-PDF Tool

A complete Python application (Web UI + CLI) that converts a YouTube lecture URL or local video into structured, print-ready PDF lecture notes with LaTeX equations and deduplicated visual keyframes.

## Architecture

1. **YouTube URL / Local Video** (`yt-dlp` / `FFmpeg`)
2. **Audio Extraction & Transcription** (`FFmpeg` + `Whisper`)
3. **Keyframe Extraction & Deduplication** (`FFmpeg` + `OpenCV` sharpness & frame-difference filtering)
4. **Multimodal AI Processing** (`Gemini` or `OpenAI` combining transcript, equations, and keyframes)
5. **Final PDF Generation** (`Markdown` + `KaTeX` + `Playwright Chromium`)

## Quick Setup

### macOS / Linux
```bash
bash setup.sh
source .venv/bin/activate
```

### Windows
```bat
setup.bat
.venv\Scripts\activate.bat
```

Add your API key to `.env` (`GEMINI_API_KEY` or `OPENAI_API_KEY`).

## Usage

### Option 1: Web UI (Recommended)
```bash
streamlit run app.py
```

### Option 2: Command Line
```bash
python lecture_to_pdf.py --url "https://www.youtube.com/watch?v=VIDEO_ID" --output notes.pdf
```

For a local `.mp4` file:
```bash
python lecture_to_pdf.py --local-video lecture.mp4 --output notes.pdf
```

### Run Unit Tests
```bash
python -m unittest discover -s tests -v
```
