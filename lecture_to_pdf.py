#!/usr/bin/env python3
"""
Automated YouTube Lecture-to-PDF Tool
-------------------------------------
Pipeline:
  1. YouTube lecture URL (or local video) -> Metadata + Audio + Video (yt-dlp)
  2. Audio extraction    -> Timestamped transcript (OpenAI Whisper)
  3. Frame extraction    -> Deduplicated, sharp keyframes (FFmpeg + OpenCV)
  4. AI processing       -> Structured lecture notes combining transcript,
                            equations, and visual content (Gemini / OpenAI)
  5. Final PDF           -> Styled HTML with KaTeX math + keyframes -> PDF
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import markdown
import numpy as np
from dotenv import load_dotenv

load_dotenv()

ProgressCallback = Callable[[int, str], None]


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str

    def format_timestamp(self) -> str:
        total_sec = int(self.start)
        mins, secs = divmod(total_sec, 60)
        hours, mins = divmod(mins, 60)
        if hours:
            return f"{hours:02d}:{mins:02d}:{secs:02d}"
        return f"{mins:02d}:{secs:02d}"


@dataclass
class Keyframe:
    timestamp_sec: float
    image_path: Path
    sharpness: float

    def format_timestamp(self) -> str:
        total_sec = int(self.timestamp_sec)
        mins, secs = divmod(total_sec, 60)
        hours, mins = divmod(mins, 60)
        if hours:
            return f"{hours:02d}:{mins:02d}:{secs:02d}"
        return f"{mins:02d}:{secs:02d}"


def check_dependencies() -> None:
    """Verify required CLI tools (ffmpeg) are available."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg is not installed or not on PATH. "
            "Install it via `brew install ffmpeg` (macOS), `sudo apt install ffmpeg` (Linux), "
            "or `winget install Gyan.FFmpeg` (Windows)."
        )


def _extract_audio_from_video(video_path: Path, audio_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "libmp3lame",
            "-q:a",
            "4",
            str(audio_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def download_lecture(url: str, work_dir: Path) -> tuple[Path, Path, dict]:
    """Download video (720p max) and audio from a YouTube URL using yt-dlp."""
    import yt_dlp

    if not url.strip().startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    video_path = work_dir / "lecture_video.mp4"
    audio_path = work_dir / "lecture_audio.mp3"

    ydl_video_opts = {
        "format": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
        "outtmpl": str(video_path),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_video_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    _extract_audio_from_video(video_path, audio_path)

    metadata = {
        "title": info.get("title", "Untitled Lecture"),
        "channel": info.get("uploader", "Unknown Instructor"),
        "duration": info.get("duration", 0),
        "url": url,
    }
    return video_path, audio_path, metadata


def prepare_local_video(local_path: Path, work_dir: Path, title: str | None = None) -> tuple[Path, Path, dict]:
    """Prepare a local video file for transcription and keyframe extraction."""
    if not local_path.exists():
        raise FileNotFoundError(f"Local video not found: {local_path}")
    audio_path = work_dir / "lecture_audio.mp3"
    _extract_audio_from_video(local_path, audio_path)
    metadata = {
        "title": title or local_path.stem.replace("_", " ").replace("-", " ").title(),
        "channel": "Local Recording",
        "duration": 0,
        "url": str(local_path.resolve()),
    }
    return local_path, audio_path, metadata


def transcribe_audio(audio_path: Path, model_size: str = "base") -> list[TranscriptSegment]:
    """Transcribe lecture audio into timestamped segments using Whisper."""
    import whisper

    model = whisper.load_model(model_size)
    result = model.transcribe(str(audio_path), verbose=False)
    return [
        TranscriptSegment(
            start=float(seg["start"]),
            end=float(seg["end"]),
            text=seg["text"].strip(),
        )
        for seg in result.get("segments", [])
        if seg.get("text", "").strip()
    ]


def laplacian_sharpness(gray_frame: np.ndarray) -> float:
    return float(cv2.Laplacian(gray_frame, cv2.CV_64F).var())


def frame_difference(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    """Normalized mean absolute pixel difference in [0.0, 1.0]."""
    diff = cv2.absdiff(gray_a, gray_b)
    return float(np.mean(diff)) / 255.0


def extract_keyframes(
    video_path: Path,
    frames_dir: Path,
    sample_interval_sec: float = 5.0,
    diff_threshold: float = 0.045,
    min_sharpness: float = 40.0,
    max_frames: int = 24,
) -> list[Keyframe]:
    """
    Use FFmpeg to sample candidate frames, then OpenCV to filter out blurry
    or redundant frames so only distinct slides/board states remain.
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = frames_dir / "raw"
    raw_dir.mkdir(exist_ok=True)

    fps_expr = f"fps=1/{sample_interval_sec}"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            fps_expr,
            str(raw_dir / "frame_%05d.jpg"),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    candidate_files = sorted(raw_dir.glob("frame_*.jpg"))
    selected: list[Keyframe] = []
    last_kept_gray: np.ndarray | None = None

    for idx, img_path in enumerate(candidate_files):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(gray, (320, 180))
        sharpness = laplacian_sharpness(gray)

        if sharpness < min_sharpness:
            continue

        if last_kept_gray is not None:
            diff = frame_difference(last_kept_gray, gray_small)
            if diff < diff_threshold:
                continue

        timestamp_sec = idx * sample_interval_sec
        final_name = f"keyframe_{len(selected) + 1:02d}_{int(timestamp_sec)}s.jpg"
        final_path = frames_dir / final_name
        shutil.copy2(img_path, final_path)

        selected.append(
            Keyframe(
                timestamp_sec=timestamp_sec,
                image_path=final_path,
                sharpness=sharpness,
            )
        )
        last_kept_gray = gray_small

        if len(selected) >= max_frames:
            break

    shutil.rmtree(raw_dir, ignore_errors=True)
    return selected


def build_ai_prompt(
    metadata: dict,
    segments: list[TranscriptSegment],
    keyframes: list[Keyframe],
) -> str:
    transcript_text = "\n".join(
        f"[{seg.format_timestamp()}] {seg.text}" for seg in segments
    )
    frame_manifest = "\n".join(
        f"- `{kf.image_path.name}` (captured at {kf.format_timestamp()})"
        for kf in keyframes
    )

    return f"""You are an expert academic note-taker and technical writer.
Convert the following lecture into comprehensive, structured lecture notes in Markdown.

### Lecture Metadata
- **Title**: {metadata['title']}
- **Instructor / Channel**: {metadata['channel']}
- **Source**: {metadata['url']}

### Available Keyframe Images
You have been provided with the following extracted video frames (in chronological order):
{frame_manifest}

### Instructions
1. Synthesize the spoken transcript AND the visual content (equations, diagrams, graphs, code, or slides visible in the keyframes).
2. Organize the notes into clear sections:
   - **Overview & Learning Objectives**
   - **Core Theory & Concepts**
   - **Mathematical Derivations & Equations** (use LaTeX `$...$` for inline math and `$$...$$` for display equations)
   - **Diagrams, Graphs & Visual Walkthroughs**
   - **Key Takeaways & Summary**
3. Whenever a keyframe illustrates an equation, derivation, diagram, or graph, embed it inline using exact Markdown image syntax with its filename:
   `![Brief descriptive caption](keyframe_XX_YYYs.jpg)`
   Only reference filenames from the Available Keyframe Images list above.
4. Write clearly, accurately, and concisely without filler. Do not invent equations or facts not supported by the transcript or frames.

### Timestamped Transcript
{transcript_text}
"""


def generate_notes_gemini(prompt: str, keyframes: list[Keyframe], model_name: str, api_key: str | None = None) -> str:
    from google import genai
    from PIL import Image

    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(api_key=api_key)
    contents: list = [prompt]
    for kf in keyframes:
        contents.append(f"Frame `{kf.image_path.name}` at {kf.format_timestamp()}:")
        contents.append(Image.open(kf.image_path))

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
    )
    return response.text or ""


def generate_notes_openai(prompt: str, keyframes: list[Keyframe], model_name: str, api_key: str | None = None) -> str:
    from openai import OpenAI

    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    client = OpenAI(api_key=api_key)
    content_parts: list[dict] = [{"type": "text", "text": prompt}]
    for kf in keyframes:
        b64 = base64.b64encode(kf.image_path.read_bytes()).decode("utf-8")
        content_parts.append(
            {"type": "text", "text": f"Frame `{kf.image_path.name}` at {kf.format_timestamp()}:"}
        )
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
            }
        )

    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content_parts}],
    )
    return response.choices[0].message.content or ""


def generate_notes_ollama(
    prompt: str,
    keyframes: list[Keyframe],
    model_name: str = "gemma3",
    base_url: str = "http://localhost:11434",
) -> str:
    """Generate structured notes using a local Ollama server (no API key required)."""
    import urllib.request

    images_b64 = [
        base64.b64encode(kf.image_path.read_bytes()).decode("utf-8")
        for kf in keyframes
    ]
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "images": images_b64,
            "stream": False,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("response", "")


def generate_notes_no_ai(
    metadata: dict,
    segments: list[TranscriptSegment],
    keyframes: list[Keyframe],
) -> str:
    """Build structured lecture notes from transcript + keyframes without any LLM or API key."""
    lines: list[str] = [
        "## Overview",
        f"- **Lecture:** {metadata['title']}",
        f"- **Instructor / Channel:** {metadata['channel']}",
        f"- **Transcript Segments:** {len(segments)}",
        f"- **Captured Keyframes:** {len(keyframes)}",
        "",
        "## Visual Keyframes & Transcript",
        "",
    ]

    kf_idx = 0
    for seg in segments:
        while kf_idx < len(keyframes) and keyframes[kf_idx].timestamp_sec <= seg.start:
            kf = keyframes[kf_idx]
            lines.append(f"### Slide / Frame at {kf.format_timestamp()}")
            lines.append(f"![Keyframe at {kf.format_timestamp()}]({kf.image_path.name})")
            lines.append("")
            kf_idx += 1
        lines.append(f"**[{seg.format_timestamp()}]** {seg.text}")
        lines.append("")

    while kf_idx < len(keyframes):
        kf = keyframes[kf_idx]
        lines.append(f"### Slide / Frame at {kf.format_timestamp()}")
        lines.append(f"![Keyframe at {kf.format_timestamp()}]({kf.image_path.name})")
        lines.append("")
        kf_idx += 1

    return "\n".join(lines)


def inline_images_as_data_uris(html_body: str, frames_dir: Path) -> str:
    """Replace local keyframe image src paths with base64 data URIs and strip any external/file src."""

    def replacer(match: re.Match[str]) -> str:
        src = match.group(1)
        img_file = frames_dir / Path(src).name
        if img_file.exists():
            b64 = base64.b64encode(img_file.read_bytes()).decode("utf-8")
            return f'src="data:image/jpeg;base64,{b64}"'
        return 'src=""'

    return re.sub(r'src="([^"]+)"', replacer, html_body)


def markdown_to_html_document(
    markdown_notes: str,
    metadata: dict,
    frames_dir: Path,
) -> str:
    """Convert structured Markdown + LaTeX into a styled HTML document."""
    math_blocks: list[str] = []

    def _stash_math(match: re.Match[str]) -> str:
        math_blocks.append(match.group(0))
        return f"@@MATH_BLOCK_{len(math_blocks) - 1}@@"

    # Escape raw HTML in Markdown to prevent XSS/SSRF in headless Chromium
    escaped_md = html.escape(markdown_notes, quote=False)
    protected_md = re.sub(r"\$\$[\s\S]+?\$\$|\$[^\n$]+?\$", _stash_math, escaped_md)
    html_body = markdown.markdown(
        protected_md,
        extensions=["fenced_code", "tables", "toc"],
    )

    for idx, block in enumerate(math_blocks):
        html_body = html_body.replace(f"@@MATH_BLOCK_{idx}@@", html.escape(block))

    html_body = inline_images_as_data_uris(html_body, frames_dir)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{html.escape(metadata['title'])}</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{
      delimiters: [
        {{left: '$$', right: '$$', display: true}},
        {{left: '$', right: '$', display: false}}
      ]
    }});"></script>
  <style>
    @page {{
      size: A4;
      margin: 20mm 18mm 22mm 18mm;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #1f2937;
      line-height: 1.6;
      font-size: 10.5pt;
    }}
    header {{
      border-bottom: 2px solid #2563eb;
      padding-bottom: 10px;
      margin-bottom: 18px;
    }}
    header h1 {{
      margin: 0 0 6px 0;
      font-size: 20pt;
      color: #111827;
    }}
    .meta {{
      font-size: 9.5pt;
      color: #4b5563;
    }}
    h2 {{
      color: #1e3a8a;
      border-bottom: 1px solid #e5e7eb;
      padding-bottom: 4px;
      margin-top: 22px;
      page-break-after: avoid;
    }}
    h3 {{
      color: #1f2937;
      margin-top: 16px;
      page-break-after: avoid;
    }}
    img {{
      display: block;
      max-width: 92%;
      margin: 14px auto;
      border: 1px solid #d1d5db;
      border-radius: 6px;
      page-break-inside: avoid;
    }}
    pre, code {{
      background: #f3f4f6;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 9pt;
    }}
    pre {{
      padding: 10px 12px;
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 14px 0;
      font-size: 9.5pt;
    }}
    th, td {{
      border: 1px solid #d1d5db;
      padding: 6px 8px;
      text-align: left;
    }}
    th {{
      background: #eff6ff;
      color: #1e3a8a;
    }}
  </style>
</head>
<body>
  <header>
    <h1>{html.escape(metadata['title'])}</h1>
    <div class="meta">
      <strong>Instructor:</strong> {html.escape(metadata['channel'])} &nbsp;|&nbsp;
      <strong>Source:</strong> {html.escape(metadata['url'])}
    </div>
  </header>
  <main>
    {html_body}
  </main>
</body>
</html>
"""


def render_pdf(
    markdown_notes: str,
    metadata: dict,
    frames_dir: Path,
    output_pdf: Path,
) -> None:
    """Render structured Markdown + LaTeX + keyframes into a polished PDF via Playwright + KaTeX."""
    from playwright.sync_api import sync_playwright

    full_html = markdown_to_html_document(markdown_notes, metadata, frames_dir)
    html_path = frames_dir.parent / "lecture_notes.html"
    html_path.write_text(full_html, encoding="utf-8")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
        page.wait_for_timeout(800)
        page.pdf(
            path=str(output_pdf),
            format="A4",
            print_background=True,
        )
        browser.close()


def run_pipeline(
    url: str | None = None,
    local_video: Path | None = None,
    output_pdf: Path = Path("lecture_notes.pdf"),
    provider: str = "gemini",
    ai_model: str | None = None,
    whisper_model: str = "base",
    frame_interval: float = 5.0,
    max_frames: int = 24,
    api_key: str | None = None,
    keep_temp: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> dict:
    """Execute the complete Lecture-to-PDF pipeline and return result details."""
    if not url and not local_video:
        raise ValueError("Either `url` or `local_video` must be provided.")

    check_dependencies()
    output_pdf = Path(output_pdf).resolve()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    def report(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)
        else:
            print(f"[{pct:3d}%] {msg}")

    temp_ctx = tempfile.TemporaryDirectory(prefix="lecture_to_pdf_")
    work_dir = Path(temp_ctx.name)
    if keep_temp:
        work_dir = output_pdf.parent / f"{output_pdf.stem}_artifacts"
        work_dir.mkdir(parents=True, exist_ok=True)

    try:
        if url:
            report(10, "Downloading YouTube lecture (yt-dlp + FFmpeg)...")
            video_path, audio_path, metadata = download_lecture(url, work_dir)
        else:
            report(10, "Preparing local lecture video (FFmpeg)...")
            video_path, audio_path, metadata = prepare_local_video(Path(local_video), work_dir)

        report(30, f"Transcribing audio with Whisper ({whisper_model})...")
        segments = transcribe_audio(audio_path, model_size=whisper_model)

        report(55, "Extracting & deduplicating keyframes (FFmpeg + OpenCV)...")
        frames_dir = work_dir / "keyframes"
        keyframes = extract_keyframes(
            video_path,
            frames_dir,
            sample_interval_sec=frame_interval,
            max_frames=max_frames,
        )

        report(75, f"Synthesizing structured lecture notes ({provider})...")
        if provider == "no-ai":
            notes_md = generate_notes_no_ai(metadata, segments, keyframes)
        elif provider == "ollama":
            prompt = build_ai_prompt(metadata, segments, keyframes)
            model_name = ai_model or "gemma3"
            notes_md = generate_notes_ollama(prompt, keyframes, model_name)
        elif provider == "gemini":
            prompt = build_ai_prompt(metadata, segments, keyframes)
            model_name = ai_model or "gemini-4-hydrogen"
            notes_md = generate_notes_gemini(prompt, keyframes, model_name, api_key=api_key)
        else:
            prompt = build_ai_prompt(metadata, segments, keyframes)
            model_name = ai_model or "gpt-4o"
            notes_md = generate_notes_openai(prompt, keyframes, model_name, api_key=api_key)

        md_path = work_dir / "lecture_notes.md"
        md_path.write_text(notes_md, encoding="utf-8")
        (work_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        report(90, "Rendering Final PDF...")
        render_pdf(notes_md, metadata, frames_dir, output_pdf)

        report(100, f"Done! Saved PDF to {output_pdf}")
        return {
            "pdf_path": output_pdf,
            "markdown": notes_md,
            "metadata": metadata,
            "segments_count": len(segments),
            "keyframes_count": len(keyframes),
            "artifacts_dir": work_dir if keep_temp else None,
        }
    finally:
        if not keep_temp:
            temp_ctx.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated YouTube Lecture-to-PDF Notes Generator"
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--url", help="YouTube lecture URL")
    source_group.add_argument("--local-video", help="Path to a local lecture video (.mp4)")
    parser.add_argument(
        "--output",
        default="lecture_notes.pdf",
        help="Output PDF file path (default: lecture_notes.pdf)",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "ollama", "no-ai"],
        default="gemini",
        help="Multimodal AI provider (default: gemini)",
    )
    parser.add_argument(
        "--ai-model",
        default=None,
        help="Model name override (default: gemini-4-hydrogen or gpt-4o)",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Whisper model size: tiny, base, small, medium, large (default: base)",
    )
    parser.add_argument(
        "--frame-interval",
        type=float,
        default=5.0,
        help="Seconds between candidate frame samples (default: 5.0)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=24,
        help="Maximum deduplicated keyframes to send to AI (default: 24)",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep intermediate audio, video, frames, and Markdown files",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_pipeline(
        url=args.url,
        local_video=Path(args.local_video) if args.local_video else None,
        output_pdf=Path(args.output),
        provider=args.provider,
        ai_model=args.ai_model,
        whisper_model=args.whisper_model,
        frame_interval=args.frame_interval,
        max_frames=args.max_frames,
        keep_temp=args.keep_temp,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
