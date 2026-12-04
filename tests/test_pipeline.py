import tempfile
import unittest
from pathlib import Path

import numpy as np

from lecture_to_pdf import (
    Keyframe,
    TranscriptSegment,
    build_ai_prompt,
    frame_difference,
    inline_images_as_data_uris,
    laplacian_sharpness,
    markdown_to_html_document,
)


class TestLectureToPdf(unittest.TestCase):
    def test_timestamp_formatting(self) -> None:
        self.assertEqual(TranscriptSegment(65.0, 70.0, "hi").format_timestamp(), "01:05")
        self.assertEqual(TranscriptSegment(3661.0, 3665.0, "hi").format_timestamp(), "01:01:01")

    def test_frame_difference_and_sharpness(self) -> None:
        blank = np.zeros((100, 100), dtype=np.uint8)
        self.assertEqual(frame_difference(blank, blank), 0.0)
        self.assertEqual(laplacian_sharpness(blank), 0.0)

        checker = np.zeros((100, 100), dtype=np.uint8)
        checker[::2, ::2] = 255
        self.assertGreater(laplacian_sharpness(checker), 100.0)
        self.assertGreater(frame_difference(blank, checker), 0.1)

    def test_markdown_to_html_preserves_math_and_inlines_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "keyframes"
            frames_dir.mkdir()
            img_path = frames_dir / "keyframe_01_10s.jpg"
            img_path.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")

            md = "# Topic\n\nEquation: $E = mc^2$\n\n![Slide](keyframe_01_10s.jpg)"
            metadata = {
                "title": "Physics 101",
                "channel": "Prof. A",
                "url": "https://example.com",
            }
            html_doc = markdown_to_html_document(md, metadata, frames_dir)
            self.assertIn("$E = mc^2$", html_doc)
            self.assertIn("data:image/jpeg;base64,", html_doc)

    def test_build_ai_prompt_includes_manifest_and_transcript(self) -> None:
        kf = Keyframe(12.0, Path("keyframe_01_12s.jpg"), 120.0)
        seg = TranscriptSegment(0.0, 5.0, "Welcome to linear algebra.")
        prompt = build_ai_prompt(
            {"title": "Linear Algebra", "channel": "MIT", "url": "https://yt.example"},
            [seg],
            [kf],
        )
        self.assertIn("keyframe_01_12s.jpg", prompt)
        self.assertIn("[00:00] Welcome to linear algebra.", prompt)


if __name__ == "__main__":
    unittest.main()
