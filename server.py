#!/usr/bin/env python3
"""
FastAPI Web Server for Lecture2PDF.
Serves the Scrolltide-styled UI at `/` and exposes `/api/generate` for PDF creation.
Run locally: python server.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from lecture_to_pdf import run_pipeline

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Lecture2PDF API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/generate")
async def generate_pdf(
    url: str = Form(default=""),
    provider: str = Form(default="no-ai"),
    ai_model: str = Form(default=""),
    whisper_model: str = Form(default="base"),
    max_frames: int = Form(default=20),
    api_key: str = Form(default=""),
    access_code: str = Form(default=""),
    video_file: UploadFile | None = File(default=None),
) -> Response:
    required_code = os.environ.get("APP_ACCESS_CODE", "").strip()
    if required_code and access_code.strip() != required_code:
        raise HTTPException(status_code=403, detail="Invalid or missing access code.")

    clean_url = url.strip()
    if not clean_url and video_file is None:
        raise HTTPException(status_code=400, detail="Provide a YouTube URL or upload a video file.")

    if provider in ("gemini", "openai"):
        env_name = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
        effective_key = api_key.strip() or os.environ.get(env_name, "").strip()
        if not effective_key:
            raise HTTPException(
                status_code=400,
                detail=f"Missing {env_name}. Enter your key or switch to No-AI mode.",
            )
    else:
        effective_key = None

    try:
        with tempfile.TemporaryDirectory(prefix="lecture_web_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            out_pdf = tmp_path / "lecture_notes.pdf"
            local_path = None

            if video_file is not None and video_file.filename:
                safe_name = Path(video_file.filename).name
                local_path = tmp_path / safe_name
                local_path.write_bytes(await video_file.read())

            result = run_pipeline(
                url=clean_url or None,
                local_video=local_path,
                output_pdf=out_pdf,
                provider=provider,
                ai_model=ai_model.strip() or None,
                whisper_model=whisper_model,
                max_frames=max(4, min(40, int(max_frames))),
                api_key=effective_key,
            )

            pdf_bytes = out_pdf.read_bytes()
            safe_title = (
                "".join(
                    c if c.isalnum() or c in (" ", "-", "_") else "_"
                    for c in result["metadata"]["title"]
                ).strip()
                or "lecture_notes"
            )

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{safe_title}.pdf"'},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {exc}") from exc


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
