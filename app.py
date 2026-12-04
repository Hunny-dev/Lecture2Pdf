#!/usr/bin/env python3
"""
Public-ready Streamlit Web UI for the Automated Lecture-to-PDF Tool.
Supports Gemini, OpenAI, local Ollama (no API key), and No-AI mode (no API key).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from lecture_to_pdf import run_pipeline

st.set_page_config(
    page_title="Lecture-to-PDF Tool",
    page_icon="📘",
    layout="centered",
)

st.title("📘 Automated Lecture-to-PDF Tool")
st.caption(
    "Convert a YouTube lecture or uploaded video into structured PDF notes with "
    "Whisper transcription, OpenCV keyframe extraction, and optional AI synthesis."
)

access_code_required = os.environ.get("APP_ACCESS_CODE", "").strip()

with st.sidebar:
    st.header("Settings")
    if access_code_required:
        entered_code = st.text_input("Access Code", type="password")
    else:
        entered_code = ""

    provider = st.selectbox(
        "AI Mode",
        ["no-ai", "gemini", "openai", "ollama"],
        index=0,
        format_func=lambda x: {
            "no-ai": "No AI (Free — Transcript + Keyframes PDF)",
            "gemini": "Google Gemini (API Key)",
            "openai": "OpenAI (API Key)",
            "ollama": "Local Ollama (Free — No API Key)",
        }[x],
    )

    ai_model = ""
    api_key_label = ""
    server_key = ""
    user_api_key = ""

    if provider in ("gemini", "openai"):
        default_model = "gemini-4-hydrogen" if provider == "gemini" else "gpt-4o"
        ai_model = st.text_input("AI Model", value=default_model)
        api_key_label = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
        server_key = os.environ.get(api_key_label, "").strip()
        user_api_key = st.text_input(
            f"Your {api_key_label}" if not server_key else f"{api_key_label} (optional override)",
            value="",
            type="password",
            help="Your key is used only for this request and is never stored.",
        )
    elif provider == "ollama":
        ai_model = st.text_input("Ollama Model", value="gemma3")
        st.info("Requires Ollama running locally at http://localhost:11434.")
    else:
        st.info("No API key required. Combines Whisper transcript + extracted keyframes into a PDF.")

    st.divider()
    whisper_model = st.selectbox("Whisper Model", ["tiny", "base", "small"], index=1)
    frame_interval = st.slider("Frame Sample Interval (sec)", 2.0, 20.0, 5.0, 1.0)
    max_frames = st.slider("Max Keyframes", 6, 30, 20, 2)

input_mode = st.radio(
    "Lecture Source",
    ["YouTube URL", "Upload Video (.mp4)"],
    horizontal=True,
)

youtube_url = ""
uploaded_video = None

if input_mode == "YouTube URL":
    youtube_url = st.text_input(
        "YouTube Lecture URL",
        placeholder="https://www.youtube.com/watch?v=...",
    )
else:
    uploaded_video = st.file_uploader("Upload Lecture Video", type=["mp4", "mkv", "mov"])

if st.button("Generate Lecture PDF", type="primary", use_container_width=True):
    if access_code_required and entered_code != access_code_required:
        st.error("Invalid or missing Access Code.")
        st.stop()

    effective_key = None
    if provider in ("gemini", "openai"):
        effective_key = user_api_key.strip() or server_key
        if not effective_key:
            st.error(f"Please enter your {api_key_label} in the sidebar, or switch AI Mode to 'No AI'.")
            st.stop()

    if input_mode == "YouTube URL" and not youtube_url.strip():
        st.error("Please enter a YouTube lecture URL.")
        st.stop()
    if input_mode == "Upload Video (.mp4)" and uploaded_video is None:
        st.error("Please upload a video file.")
        st.stop()

    progress_bar = st.progress(0)
    status_text = st.empty()

    def on_progress(pct: int, msg: str) -> None:
        progress_bar.progress(pct)
        status_text.info(msg)

    try:
        with tempfile.TemporaryDirectory(prefix="lecture_ui_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            out_pdf = tmp_path / "lecture_notes.pdf"
            local_path = None

            if uploaded_video is not None:
                local_path = tmp_path / Path(uploaded_video.name).name
                local_path.write_bytes(uploaded_video.getbuffer())

            result = run_pipeline(
                url=youtube_url.strip() if youtube_url else None,
                local_video=local_path,
                output_pdf=out_pdf,
                provider=provider,
                ai_model=ai_model.strip() or None,
                whisper_model=whisper_model,
                frame_interval=frame_interval,
                max_frames=max_frames,
                api_key=effective_key,
                progress_cb=on_progress,
            )

            pdf_bytes = out_pdf.read_bytes()
            safe_title = (
                "".join(
                    c if c.isalnum() or c in (" ", "-", "_") else "_"
                    for c in result["metadata"]["title"]
                ).strip()
                or "lecture_notes"
            )
            outputs_dir = Path(__file__).resolve().parent / "outputs"
            outputs_dir.mkdir(exist_ok=True)
            saved_pdf = outputs_dir / f"{safe_title}.pdf"
            saved_pdf.write_bytes(pdf_bytes)

        st.success(
            f"Generated notes from {result['segments_count']} transcript segments "
            f"and {result['keyframes_count']} keyframes. Saved to: {saved_pdf}"
        )
        st.download_button(
            label="⬇️ Download Final PDF",
            data=pdf_bytes,
            file_name=f"{safe_title}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

        with st.expander("Preview Generated Markdown Notes"):
            st.markdown(result["markdown"])

    except Exception as exc:
        st.error(f"Pipeline failed: {exc}")
