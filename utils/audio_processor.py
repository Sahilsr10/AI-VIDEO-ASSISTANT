"""Audio acquisition, normalization, and chunking utilities."""

import importlib.util
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlparse

import yt_dlp
from pydub import AudioSegment

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")

DOWNLOAD_DIR = "downloads"
SUPPORTED_UPLOAD_EXTENSIONS = {"mp4", "mp3", "wav", "m4a", "mov", "mkv", "webm", "ogg", "flac"}


def ensure_ffmpeg() -> None:
    """Verify FFmpeg is available on PATH before running audio conversions."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg binary not found on PATH. Install FFmpeg locally "
            "(e.g. 'brew install ffmpeg' or 'apt install ffmpeg') or include 'ffmpeg' in packages.txt."
        )


def is_url(source: str) -> bool:
    """Return True if source looks like an HTTP(S) URL."""
    parsed = urlparse(source.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _create_run_dir(base_dir: str = DOWNLOAD_DIR) -> Path:
    """Create an isolated per-run directory for temporary audio artifacts."""
    run_dir = Path(base_dir) / f"run_{uuid.uuid4().hex[:12]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    basename = os.path.basename(filename or "uploaded_media")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", basename).strip("._")
    return cleaned or "uploaded_media"


def download_youtube_audio(url: str, output_dir: str | None = None) -> str:
    """Download audio from a YouTube URL and export it as a 16kHz mono WAV file."""
    ensure_ffmpeg()
    target_dir = Path(output_dir) if output_dir else _create_run_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    outtmpl = str(target_dir / "%(id)s.%(ext)s")
    js_runtimes = {
        runtime: {"path": path}
        for runtime in ("deno", "node", "bun")
        if (path := shutil.which(runtime))
    }
    ydl_opts: dict = {
        "format": "bestaudio*/bestaudio/best",
        "outtmpl": outtmpl,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "postprocessor_args": ["-ac", "1", "-ar", "16000"],
        "quiet": True,
        "no_warnings": True,
    }
    if js_runtimes:
        ydl_opts["js_runtimes"] = js_runtimes
    if importlib.util.find_spec("yt_dlp_ejs") is None:
        ydl_opts["remote_components"] = ["ejs:github"]

    cookies_file = os.getenv("YT_DLP_COOKIES_FILE", "").strip()
    cookies_browser = os.getenv("YT_DLP_COOKIES_BROWSER", "").strip()
    if cookies_file:
        ydl_opts["cookiefile"] = cookies_file
    elif cookies_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_browser,)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            prepared = ydl.prepare_filename(info)
            wav_path = os.path.splitext(prepared)[0] + ".wav"
    except yt_dlp.utils.DownloadError as exc:
        cleaned_msg = _ANSI_ESCAPE_RE.sub("", str(exc)).strip()
        if "sign in to confirm" in cleaned_msg.lower() or "not a bot" in cleaned_msg.lower():
            raise RuntimeError(
                "YouTube requires authentication for this video. "
                "Switch to 'Upload File' to upload media directly, or set "
                "YT_DLP_COOKIES_BROWSER=chrome (or YT_DLP_COOKIES_FILE) in .env for local runs."
            ) from exc
        raise RuntimeError(f"YouTube download failed: {cleaned_msg}") from exc

    if not os.path.isfile(wav_path):
        wav_candidates = list(target_dir.glob("*.wav"))
        if not wav_candidates:
            raise FileNotFoundError(f"Failed to locate extracted WAV file for URL: {url}")
        wav_path = str(wav_candidates[0])

    return wav_path


def convert_to_wav(input_path: str, output_dir: str | None = None) -> str:
    """Convert a local audio/video file to 16kHz mono WAV format using pydub."""
    ensure_ffmpeg()
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Media file not found: {input_path}")

    target_dir = Path(output_dir) if output_dir else _create_run_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(input_path).stem or "audio"
    output_path = str(target_dir / f"{_sanitize_filename(stem)}_converted.wav")

    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path


def save_uploaded_file(uploaded_file: BinaryIO, output_dir: str | None = None) -> str:
    """Persist an uploaded Streamlit/file-like object safely into a run directory."""
    target_dir = Path(output_dir) if output_dir else _create_run_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_name = _sanitize_filename(getattr(uploaded_file, "name", "upload.mp4"))
    dest_path = target_dir / safe_name

    if hasattr(uploaded_file, "getbuffer"):
        dest_path.write_bytes(uploaded_file.getbuffer())
    else:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        dest_path.write_bytes(uploaded_file.read())

    return str(dest_path)


def chunk_audio(wav_path: str, chunk_minutes: int = 5) -> list[str]:
    """Split a WAV file into fixed-duration chunks (5 min ~ 9.6 MB at 16kHz mono)."""
    if chunk_minutes <= 0:
        raise ValueError("chunk_minutes must be a positive integer.")
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    audio = AudioSegment.from_wav(wav_path)
    if len(audio) == 0:
        raise ValueError("Audio file contains 0 milliseconds of audio.")

    chunk_ms = chunk_minutes * 60 * 1000
    base_stem = Path(wav_path).with_suffix("")
    chunks: list[str] = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{base_stem}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


def process_input(
    source: str | None = None,
    uploaded_file: BinaryIO | None = None,
    chunk_minutes: int = 5,
) -> list[str]:
    """Acquire audio from a URL, local file path, or uploaded file and split into WAV chunks."""
    run_dir = _create_run_dir()

    if uploaded_file is not None:
        saved_path = save_uploaded_audio_path(uploaded_file, str(run_dir))
        wav_path = convert_to_wav(saved_path, output_dir=str(run_dir))
    elif source and source.strip():
        cleaned = source.strip()
        if is_url(cleaned):
            wav_path = download_youtube_audio(cleaned, output_dir=str(run_dir))
        else:
            wav_path = convert_to_wav(cleaned, output_dir=str(run_dir))
    else:
        raise ValueError("Provide a valid YouTube URL, local file path, or uploaded file.")

    return chunk_audio(wav_path, chunk_minutes=chunk_minutes)


def save_uploaded_audio_path(uploaded_file: BinaryIO, output_dir: str) -> str:
    """Validate extension and save an uploaded file to output_dir."""
    name = getattr(uploaded_file, "name", "")
    ext = Path(name).suffix.lstrip(".").lower()
    if ext and ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '.{ext}'. Supported: {', '.join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))}"
        )
    return save_uploaded_file(uploaded_file, output_dir=output_dir)


def cleanup_audio_artifacts(chunk_paths: list[str]) -> None:
    """Remove temporary run directories created during audio preprocessing."""
    seen_dirs: set[Path] = set()
    base_dir = Path(DOWNLOAD_DIR).resolve()

    for path_str in chunk_paths:
        parent = Path(path_str).resolve().parent
        if parent != base_dir and base_dir in parent.parents and parent not in seen_dirs:
            seen_dirs.add(parent)
            shutil.rmtree(parent, ignore_errors=True)
