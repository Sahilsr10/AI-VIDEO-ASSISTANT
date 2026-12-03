"""Unit tests for audio preprocessing, chunking, upload sanitization, and cleanup."""

import io
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import yt_dlp

from utils.audio_processor import (
    chunk_audio,
    convert_to_wav,
    download_youtube_audio,
    ensure_ffmpeg,
    is_url,
    process_input,
    save_uploaded_audio_path,
)


def _write_silent_wav(path: Path, duration_ms: int = 1200, sample_rate: int = 16000) -> None:
    num_frames = int(sample_rate * (duration_ms / 1000.0))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames)


class AudioProcessorTests(unittest.TestCase):
    def test_is_url(self) -> None:
        self.assertTrue(is_url("https://www.youtube.com/watch?v=abc123"))
        self.assertTrue(is_url("http://example.com/video.mp4"))
        self.assertFalse(is_url("/tmp/meeting.mp4"))
        self.assertFalse(is_url("meeting.mp4"))

    def test_ensure_ffmpeg_raises_when_missing(self) -> None:
        with patch("utils.audio_processor.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                ensure_ffmpeg()

    def test_convert_and_chunk_wav_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_wav = Path(tmpdir) / "sample.wav"
            _write_silent_wav(src_wav, duration_ms=1000)

            converted = convert_to_wav(str(src_wav), output_dir=tmpdir)
            self.assertTrue(os.path.isfile(converted))

            chunks = chunk_audio(converted, chunk_minutes=1)
            self.assertEqual(len(chunks), 1)
            self.assertTrue(os.path.isfile(chunks[0]))

    def test_save_uploaded_audio_sanitizes_path_and_rejects_bad_ext(self) -> None:
        class FakeUpload(io.BytesIO):
            def __init__(self, name: str, data: bytes):
                super().__init__(data)
                self.name = name

        with tempfile.TemporaryDirectory() as tmpdir:
            safe_upload = FakeUpload("../../etc/meeting.wav", b"RIFFDATA")
            saved = save_uploaded_audio_path(safe_upload, tmpdir)
            self.assertEqual(Path(saved).parent.resolve(), Path(tmpdir).resolve())
            self.assertEqual(Path(saved).name, "meeting.wav")

            bad_upload = FakeUpload("malware.exe", b"MZ")
            with self.assertRaises(ValueError):
                save_uploaded_audio_path(bad_upload, tmpdir)

    def test_process_input_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            process_input(source="/nonexistent/path/video.mp4")

    def test_download_youtube_audio_surfaces_clean_auth_message_and_uses_cookies(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("utils.audio_processor.ensure_ffmpeg"), patch(
                "utils.audio_processor.yt_dlp.YoutubeDL"
            ) as mock_ydl_cls, patch.dict(os.environ, {"YT_DLP_COOKIES_BROWSER": "chrome"}):
                mock_ydl = mock_ydl_cls.return_value.__enter__.return_value
                mock_ydl.extract_info.side_effect = yt_dlp.utils.DownloadError(
                    "\x1b[0;31mERROR:\x1b[0m Sign in to confirm you're not a bot."
                )
                with self.assertRaises(RuntimeError) as ctx:
                    download_youtube_audio("https://youtube.com/watch?v=test", output_dir=tmpdir)

                opts = mock_ydl_cls.call_args.args[0]
                self.assertEqual(opts.get("cookiesfrombrowser"), ("chrome",))
                self.assertEqual(opts.get("format"), "bestaudio*/bestaudio/best")
                self.assertNotIn("\x1b", str(ctx.exception))
                self.assertIn("Upload File", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
